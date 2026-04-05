from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import time

import torch

from reshedge.execution.hedging_engine import HedgingEngine
from reshedge.markets.base import OuterMarketModel
from reshedge.risk.base import RiskMeasure
from reshedge.simulation.simulation_grid import SimulationGrid


@dataclass(slots=True)
class TrainingSummary:
    train_losses: list[float]
    val_losses: list[float]
    learning_rates: list[float]
    best_val_loss: float
    best_iteration: int
    stopped_early: bool
    stop_reason: str
    elapsed_seconds: float


def _get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def _optimizer_parameters(optimizer: torch.optim.Optimizer) -> list[torch.nn.Parameter]:
    return list(
        chain.from_iterable(
            group["params"] for group in optimizer.param_groups
        )
    )


def _clone_policy_state(
    policy: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in policy.state_dict().items()
    }


class HedgingTrainer:
    """Coordinates simulation, hedging, and risk minimization."""

    def __init__(
        self,
        *,
        model: OuterMarketModel,
        hedging_engine: HedgingEngine,
        risk_measure: RiskMeasure,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        self.model = model
        self.hedging_engine = hedging_engine
        self.risk_measure = risk_measure
        self.optimizer = optimizer

        self.control_grid: SimulationGrid | None = None

    def set_control_grid(self, control_grid: SimulationGrid) -> None:
        self.control_grid = control_grid
        self.hedging_engine.bind(control_grid)
        self.model.bind(self.hedging_engine.require_master_grid())

    def train(
        self,
        *,
        n_iterations: int,
        batch_size: int,
        val_batch_size: int = 4096,
        validate_every: int = 5,
        early_stopping_patience: int = 15,
        early_stopping_min_delta: float = 1e-3,
        early_stopping_warmup: int = 10,
        scheduler_warmup_iterations: int = 0,
        checkpoint_warmup_iterations: int = 0,
        lr_decay_factor: float = 0.5,
        lr_patience: int = 5,
        min_learning_rate: float = 1e-5,
        reload_best_checkpoint_on_lr_drop: bool = True,
        max_grad_norm: float | None = 2.0,
        crn_refresh_freq: int | None = 50,
        verbose: bool = False,
    ) -> TrainingSummary:
        if n_iterations <= 0:
            raise ValueError("n_iterations must be strictly positive.")
        if batch_size <= 0 or val_batch_size <= 0:
            raise ValueError("batch_size and val_batch_size must be strictly positive.")
        if validate_every <= 0:
            raise ValueError("validate_every must be strictly positive.")
        if early_stopping_warmup < 0:
            raise ValueError("early_stopping_warmup must be non-negative.")
        if scheduler_warmup_iterations < 0:
            raise ValueError("scheduler_warmup_iterations must be non-negative.")
        if checkpoint_warmup_iterations < 0:
            raise ValueError("checkpoint_warmup_iterations must be non-negative.")
        if self.control_grid is None:
            raise RuntimeError("Call set_control_grid(control_grid) before train().")

        train_losses: list[float] = []
        val_losses: list[float] = []
        learning_rates: list[float] = []
        validation_iterations: list[int] = []

        best_val_loss = float("inf")
        best_iteration = -1
        best_policy_state: dict[str, torch.Tensor] | None = None
        no_improvement_count = 0
        stopped_early = False
        stop_reason = "reached_max_iterations"
        early_stopping_start_iteration = max(
            early_stopping_warmup,
            scheduler_warmup_iterations,
            checkpoint_warmup_iterations,
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=lr_decay_factor,
            patience=lr_patience,
            threshold=early_stopping_min_delta,
            threshold_mode="abs",
            min_lr=min_learning_rate,
        )

        with torch.no_grad():
            validation_simulation = self.model.simulate(batch_size=val_batch_size)
            training_simulation = self.model.simulate(batch_size=batch_size)

        start_time = time.perf_counter()
        optimized_parameters = _optimizer_parameters(self.optimizer)

        for iteration in range(n_iterations):
            self.hedging_engine.policy.train()
            self.optimizer.zero_grad(set_to_none=True)

            if crn_refresh_freq and iteration > 0 and iteration % crn_refresh_freq == 0:
                with torch.no_grad():
                    training_simulation = self.model.simulate(batch_size=batch_size)

            hedge_result = self.hedging_engine.run(training_simulation)
            loss = self.risk_measure.evaluate(hedge_result)
            loss.backward()

            if max_grad_norm is not None and optimized_parameters:
                torch.nn.utils.clip_grad_norm_(optimized_parameters, max_grad_norm)
            self.optimizer.step()

            train_loss_value = float(loss.item())
            train_losses.append(train_loss_value)
            learning_rates.append(_get_learning_rate(self.optimizer))

            message = (
                f"iter={iteration}, train_loss={train_loss_value:.6f}, "
                f"lr={learning_rates[-1]:.6g}"
            )

            if iteration % validate_every == 0:
                self.hedging_engine.policy.eval()
                with torch.no_grad():
                    validation_result = self.hedging_engine.run(validation_simulation)
                    validation_loss = self.risk_measure.evaluate(validation_result)

                val_loss_value = float(validation_loss.item())
                val_losses.append(val_loss_value)
                validation_iterations.append(iteration)

                scheduler_is_active = iteration >= scheduler_warmup_iterations
                lr_before = _get_learning_rate(self.optimizer)
                if scheduler_is_active:
                    scheduler.step(val_loss_value)
                lr_after = _get_learning_rate(self.optimizer)

                checkpoint_tracking_is_active = iteration >= checkpoint_warmup_iterations
                if checkpoint_tracking_is_active and (
                    best_policy_state is None
                    or val_loss_value < best_val_loss - early_stopping_min_delta
                ):
                    best_val_loss = val_loss_value
                    best_iteration = iteration
                    no_improvement_count = 0
                    best_policy_state = _clone_policy_state(self.hedging_engine.policy)
                elif (
                    checkpoint_tracking_is_active
                    and iteration >= early_stopping_start_iteration
                ):
                    no_improvement_count += 1

                if (
                    reload_best_checkpoint_on_lr_drop
                    and scheduler_is_active
                    and lr_after < lr_before - 1e-15
                    and best_policy_state is not None
                ):
                    self.hedging_engine.policy.load_state_dict(best_policy_state)
                    message += ", reloaded_best_checkpoint=True"

                message += f", val_loss={val_loss_value:.6f}"
                if best_policy_state is None:
                    message += ", best_val=tracking_warmup"
                else:
                    message += f", best_val={best_val_loss:.6f}"

                if (
                    iteration >= early_stopping_start_iteration
                    and no_improvement_count >= early_stopping_patience
                ):
                    stopped_early = True
                    stop_reason = "validation_plateau"
                    if verbose:
                        print(message)
                    break

                if (
                    scheduler_is_active
                    and iteration >= early_stopping_start_iteration
                    and _get_learning_rate(self.optimizer) <= min_learning_rate + 1e-12
                    and no_improvement_count > 0
                ):
                    stopped_early = True
                    stop_reason = "min_learning_rate_reached"
                    if verbose:
                        print(message)
                    break

            if verbose:
                print(message)

        if best_policy_state is not None:
            self.hedging_engine.policy.load_state_dict(best_policy_state)
        elif val_losses:
            best_val_loss = min(val_losses)
            best_index = val_losses.index(best_val_loss)
            best_iteration = validation_iterations[best_index]

        elapsed_seconds = time.perf_counter() - start_time
        return TrainingSummary(
            train_losses=train_losses,
            val_losses=val_losses,
            learning_rates=learning_rates,
            best_val_loss=best_val_loss,
            best_iteration=best_iteration,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            elapsed_seconds=elapsed_seconds,
        )
