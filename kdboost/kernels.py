"""Covariance-kernel interface for KDBoost.

Kernel parameters are represented on an unconstrained log scale where
appropriate.  The interface is deliberately NumPy-only: it supplies the
covariance matrices and their parameter derivatives needed by the exact GP
likelihood and Fisher geometry without tying KDBoost to a GP framework.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike


def _as_2d_float(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _validate_pair(x1: ArrayLike, x2: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    left = _as_2d_float(x1, "x1")
    right = _as_2d_float(x2, "x2")
    if left.shape[1] != right.shape[1]:
        raise ValueError("x1 and x2 must have the same number of columns")
    return left, right


def _squared_distances(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    left_norm = np.sum(x1 * x1, axis=1)[:, None]
    right_norm = np.sum(x2 * x2, axis=1)[None, :]
    return np.maximum(left_norm + right_norm - 2.0 * (x1 @ x2.T), 0.0)


class Kernel(ABC):
    """Interface consumed by KDBoost's exact Gaussian-process component."""

    parameter_names: tuple[str, ...]
    parameter_bounds: tuple[tuple[float, float], ...]

    def validate_parameters(self, parameters: ArrayLike) -> np.ndarray:
        values = np.asarray(parameters, dtype=float)
        expected = len(self.parameter_names)
        if values.shape != (expected,):
            raise ValueError(
                f"{type(self).__name__} expects {expected} parameters "
                f"{self.parameter_names}, received shape {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("kernel parameters must be finite")
        return values

    @abstractmethod
    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        """Map the legacy GP initialization onto this kernel's parameters."""

    @abstractmethod
    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        """Return the cross-covariance ``K(x1, x2)``."""

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        """Return ``dK(x,x)/d parameter_j`` using a stable fallback.

        Built-in kernels override this with analytic derivatives.  The finite-
        difference fallback makes custom differentiable kernels immediately
        usable for profiling and kernel fitting, albeit less efficiently.
        """
        points = _as_2d_float(x, "x")
        values = self.validate_parameters(parameters)
        derivatives = []
        for index in range(values.size):
            step = 1e-5 * max(1.0, abs(values[index]))
            upper = values.copy()
            lower = values.copy()
            upper[index] += step
            lower[index] -= step
            derivatives.append(
                (self.matrix(points, points, upper) - self.matrix(points, points, lower))
                / (2.0 * step)
            )
        return np.stack(derivatives)

    def penalty(self, parameters: ArrayLike) -> float:
        """Optional regularization added during kernel-parameter optimization."""
        self.validate_parameters(parameters)
        return 0.0


@dataclass(frozen=True)
class KernelComponent:
    """A named kernel applied to selected joint-representation columns."""

    name: str
    kernel: Kernel
    columns: slice | Sequence[int]

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("component name must be nonempty")
        if not isinstance(self.kernel, Kernel):
            raise TypeError("component kernel must implement the Kernel interface")
        if not isinstance(self.columns, slice):
            columns = tuple(int(column) for column in self.columns)
            if not columns:
                raise ValueError("component columns must be nonempty")
            if len(set(columns)) != len(columns):
                raise ValueError("component columns must not contain duplicates")
            object.__setattr__(self, "columns", columns)

    def select(self, representation: np.ndarray) -> np.ndarray:
        selected = representation[:, self.columns]
        if selected.ndim != 2 or selected.shape[1] == 0:
            raise ValueError(f"component {self.name!r} selects no columns")
        return selected


class AdditiveKernel(Kernel):
    """Sum of named kernels acting on columns of a joint representation."""

    def __init__(self, components: Sequence[KernelComponent]) -> None:
        self.components = tuple(components)
        if not self.components:
            raise ValueError("AdditiveKernel requires at least one component")
        names = [component.name for component in self.components]
        if len(set(names)) != len(names):
            raise ValueError("component names must be unique")
        self.parameter_names = tuple(
            f"{component.name}__{name}"
            for component in self.components
            for name in component.kernel.parameter_names
        )
        self.parameter_bounds = tuple(
            bound for component in self.components for bound in component.kernel.parameter_bounds
        )

    def _parts(self, parameters: ArrayLike):
        values = self.validate_parameters(parameters)
        offset = 0
        for component in self.components:
            size = len(component.kernel.parameter_names)
            yield component, values[offset : offset + size]
            offset += size

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        # Treat the legacy variance argument as the requested total GP variance.
        component_log_variance = log_variance - np.log(len(self.components))
        return np.concatenate(
            [
                component.kernel.initial_parameters(component_log_variance, log_lengthscale)
                for component in self.components
            ]
        )

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        left, right = _validate_pair(x1, x2)
        covariance = np.zeros((left.shape[0], right.shape[0]), dtype=float)
        for component, component_parameters in self._parts(parameters):
            covariance += component.kernel.matrix(
                component.select(left),
                component.select(right),
                component_parameters,
            )
        return covariance

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        points = _as_2d_float(x, "x")
        return np.concatenate(
            [
                component.kernel.derivatives(component.select(points), component_parameters)
                for component, component_parameters in self._parts(parameters)
            ],
            axis=0,
        )

    def component_variances(self, parameters: ArrayLike) -> dict[str, float]:
        """Return fitted variance parameters for variance-scaled components."""
        variances: dict[str, float] = {}
        for component, component_parameters in self._parts(parameters):
            names = component.kernel.parameter_names
            if "log_variance" in names:
                index = names.index("log_variance")
                variances[component.name] = float(np.exp(component_parameters[index]))
        return variances


class MixtureKernel(Kernel):
    """Interpretable multiple kernel with total variance and simplex weights.

    Component kernels must expose one ``log_variance`` parameter. That scale is
    removed from each component and replaced by a shared total variance. Any
    remaining component-specific shape parameters are retained and optimized.
    """

    def __init__(self, components: Sequence[KernelComponent]) -> None:
        self.components = tuple(components)
        if not self.components:
            raise ValueError("MixtureKernel requires at least one component")
        names = [component.name for component in self.components]
        if len(set(names)) != len(names):
            raise ValueError("component names must be unique")

        self._variance_indices: list[int] = []
        self._shape_indices: list[tuple[int, ...]] = []
        parameter_names = ["log_total_variance"]
        parameter_bounds: list[tuple[float, float]] = [(-7.0, 3.0)]
        parameter_names.extend(f"mixture__{name}_logit" for name in names[1:])
        parameter_bounds.extend((-7.0, 7.0) for _ in names[1:])
        representation_groups: dict[str, tuple[int, ...]] = {}
        for component in self.components:
            component_names = tuple(component.kernel.parameter_names)
            if component_names.count("log_variance") != 1:
                raise ValueError(
                    "each MixtureKernel component must have exactly one log_variance parameter"
                )
            variance_index = component_names.index("log_variance")
            self._variance_indices.append(variance_index)
            shape_indices = tuple(
                index for index in range(len(component_names)) if index != variance_index
            )
            self._shape_indices.append(shape_indices)
            group_start = len(parameter_names)
            for index in shape_indices:
                parameter_names.append(f"{component.name}__{component_names[index]}")
                parameter_bounds.append(component.kernel.parameter_bounds[index])
            representation_groups[component.name] = tuple(range(group_start, len(parameter_names)))
        self.parameter_names = tuple(parameter_names)
        self.parameter_bounds = tuple(parameter_bounds)
        mixture_stop = len(self.components)
        self.parameter_groups = {
            "total_variance": (0,),
            "mixture": tuple(range(1, mixture_stop)),
            "representations": representation_groups,
        }

    @staticmethod
    def _reference_softmax(free_logits: np.ndarray) -> np.ndarray:
        logits = np.concatenate(([0.0], free_logits))
        logits -= np.max(logits)
        weights = np.exp(logits)
        return weights / weights.sum()

    def _unpack(self, parameters: ArrayLike):
        values = self.validate_parameters(parameters)
        n_logits = len(self.components) - 1
        weights = self._reference_softmax(values[1 : 1 + n_logits])
        offset = 1 + n_logits
        component_parameters = []
        for component, variance_index, shape_indices in zip(
            self.components, self._variance_indices, self._shape_indices
        ):
            current = np.zeros(len(component.kernel.parameter_names), dtype=float)
            current[variance_index] = 0.0
            for shape_index in shape_indices:
                current[shape_index] = values[offset]
                offset += 1
            component_parameters.append(current)
        return values[0], weights, tuple(component_parameters)

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        output = [float(log_variance)]
        output.extend(0.0 for _ in self.components[1:])
        for component, variance_index, shape_indices in zip(
            self.components, self._variance_indices, self._shape_indices
        ):
            initial = component.kernel.initial_parameters(
                log_variance - np.log(len(self.components)), log_lengthscale
            )
            initial = component.kernel.validate_parameters(initial)
            del variance_index
            output.extend(float(initial[index]) for index in shape_indices)
        return np.asarray(output, dtype=float)

    def base_component_matrices(
        self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike
    ) -> dict[str, np.ndarray]:
        left, right = _validate_pair(x1, x2)
        _, _, component_parameters = self._unpack(parameters)
        return {
            component.name: component.kernel.matrix(
                component.select(left),
                component.select(right),
                current,
            )
            for component, current in zip(self.components, component_parameters)
        }

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        log_variance, weights, _ = self._unpack(parameters)
        matrices = self.base_component_matrices(x1, x2, parameters)
        mixture = sum(
            weight * matrices[component.name] for weight, component in zip(weights, self.components)
        )
        return np.exp(log_variance) * mixture

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        points = _as_2d_float(x, "x")
        log_variance, weights, component_parameters = self._unpack(parameters)
        total_variance = np.exp(log_variance)
        matrices = self.base_component_matrices(points, points, parameters)
        base = [matrices[component.name] for component in self.components]
        mixture = sum(weight * matrix for weight, matrix in zip(weights, base))
        output = [total_variance * mixture]
        for index in range(1, len(self.components)):
            output.append(total_variance * weights[index] * (base[index] - mixture))
        for component, weight, current, variance_index, shape_indices in zip(
            self.components,
            weights,
            component_parameters,
            self._variance_indices,
            self._shape_indices,
        ):
            component_derivatives = component.kernel.derivatives(component.select(points), current)
            del variance_index
            output.extend(
                total_variance * weight * component_derivatives[index] for index in shape_indices
            )
        return np.stack(output)

    def total_variance(self, parameters: ArrayLike) -> float:
        log_variance, _, _ = self._unpack(parameters)
        return float(np.exp(log_variance))

    def component_weights(self, parameters: ArrayLike) -> dict[str, float]:
        _, weights, _ = self._unpack(parameters)
        return {
            component.name: float(weight) for component, weight in zip(self.components, weights)
        }

    def component_variances(self, parameters: ArrayLike) -> dict[str, float]:
        total = self.total_variance(parameters)
        return {name: total * weight for name, weight in self.component_weights(parameters).items()}

    def without_components(self, names: Sequence[str]) -> "MixtureKernel":
        """Return a restricted mixture with the named components removed."""
        omitted = set(names)
        unknown = omitted - {component.name for component in self.components}
        if unknown:
            raise KeyError(f"unknown mixture components: {sorted(unknown)}")
        retained = [component for component in self.components if component.name not in omitted]
        if not retained:
            raise ValueError("a restricted mixture must retain at least one component")
        return MixtureKernel(retained)

    def map_parameters_to(self, parameters: ArrayLike, target: "MixtureKernel") -> np.ndarray:
        """Map a fitted mixture to a subset mixture for warm initialization."""
        source_names = {component.name for component in self.components}
        target_names = [component.name for component in target.components]
        if not set(target_names) <= source_names:
            raise ValueError("target mixture must contain a subset of source components")
        log_variance, weights, component_parameters = self._unpack(parameters)
        weights_by_name = {
            component.name: weight for component, weight in zip(self.components, weights)
        }
        retained_weights = np.asarray([weights_by_name[name] for name in target_names], dtype=float)
        retained_weights /= retained_weights.sum()
        output = [float(log_variance)]
        output.extend(
            float(np.log(retained_weights[index] / retained_weights[0]))
            for index in range(1, len(retained_weights))
        )
        parameters_by_name = {
            component.name: current
            for component, current in zip(self.components, component_parameters)
        }
        for component, shape_indices in zip(target.components, target._shape_indices):
            current = parameters_by_name[component.name]
            output.extend(float(current[index]) for index in shape_indices)
        return target.validate_parameters(np.asarray(output, dtype=float))


class CalibratedInteractionKernel(Kernel):
    """PSD two-view mixture with power calibration and optional interaction.

    Each view is a unit-variance kernel. Its similarity scale is calibrated by
    a convex mixture of integer Hadamard powers. The covariance is a convex
    mixture of the two calibrated main kernels and, optionally, their
    Hadamard product, multiplied by one total variance parameter.
    """

    def __init__(
        self,
        first: KernelComponent,
        second: KernelComponent,
        *,
        powers: Sequence[int] = (1, 2, 4),
        include_interaction: bool = True,
    ) -> None:
        self.components = (first, second)
        if first.name == second.name:
            raise ValueError("component names must be unique")
        for component in self.components:
            if component.kernel.parameter_names != ("log_variance",):
                raise ValueError(
                    "CalibratedInteractionKernel requires unit-scale kernels "
                    "with only a log_variance parameter"
                )
        self.powers = tuple(int(power) for power in powers)
        if not self.powers or self.powers[0] != 1:
            raise ValueError("powers must start with one")
        if any(power < 1 for power in self.powers):
            raise ValueError("powers must be positive integers")
        if len(set(self.powers)) != len(self.powers):
            raise ValueError("powers must be unique")
        self.include_interaction = bool(include_interaction)
        effect_names = [first.name, second.name]
        if self.include_interaction:
            effect_names.append(f"{first.name}x{second.name}")
        self.effect_names = tuple(effect_names)
        names = ["log_total_variance"]
        names.extend(f"mixture__{name}_logit" for name in self.effect_names[1:])
        for component in self.components:
            names.extend(f"{component.name}__power{power}_logit" for power in self.powers[1:])
        self.parameter_names = tuple(names)
        self.parameter_bounds = ((-7.0, 3.0),) + tuple((-7.0, 7.0) for _ in names[1:])

    @staticmethod
    def _reference_softmax(free_logits: np.ndarray) -> np.ndarray:
        logits = np.concatenate(([0.0], free_logits))
        logits -= np.max(logits)
        weights = np.exp(logits)
        return weights / weights.sum()

    def _unpack(self, parameters: ArrayLike):
        values = self.validate_parameters(parameters)
        n_effect_logits = len(self.effect_names) - 1
        n_power_logits = len(self.powers) - 1
        offset = 1
        effect_weights = self._reference_softmax(values[offset : offset + n_effect_logits])
        offset += n_effect_logits
        power_weights = []
        for _ in self.components:
            power_weights.append(self._reference_softmax(values[offset : offset + n_power_logits]))
            offset += n_power_logits
        return values[0], effect_weights, tuple(power_weights)

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        del log_lengthscale
        if self.include_interaction:
            effect_logits = [0.0, np.log(0.02 / 0.49)]
        else:
            effect_logits = [0.0]
        power_logits = []
        if len(self.powers) > 1:
            remaining = 0.1 / (len(self.powers) - 1)
            power_logits = [np.log(remaining / 0.9)] * (len(self.powers) - 1)
        return np.asarray(
            [log_variance, *effect_logits, *power_logits, *power_logits],
            dtype=float,
        )

    def _base_matrices(self, left: np.ndarray, right: np.ndarray):
        return tuple(
            component.kernel.matrix(
                component.select(left), component.select(right), np.array([0.0])
            )
            for component in self.components
        )

    def _calibrated(self, base: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return sum(weight * np.power(base, power) for weight, power in zip(weights, self.powers))

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        left, right = _validate_pair(x1, x2)
        log_variance, effect_weights, power_weights = self._unpack(parameters)
        bases = self._base_matrices(left, right)
        calibrated = tuple(
            self._calibrated(base, weights) for base, weights in zip(bases, power_weights)
        )
        effects = [calibrated[0], calibrated[1]]
        if self.include_interaction:
            effects.append(calibrated[0] * calibrated[1])
        mixture = sum(weight * effect for weight, effect in zip(effect_weights, effects))
        return np.exp(log_variance) * mixture

    def effect_matrices(
        self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike
    ) -> dict[str, np.ndarray]:
        """Return unit-diagonal calibrated main and interaction directions."""
        left, right = _validate_pair(x1, x2)
        _, _, power_weights = self._unpack(parameters)
        bases = self._base_matrices(left, right)
        calibrated = tuple(
            self._calibrated(base, weights) for base, weights in zip(bases, power_weights)
        )
        effects = [calibrated[0], calibrated[1]]
        if self.include_interaction:
            effects.append(calibrated[0] * calibrated[1])
        return dict(zip(self.effect_names, effects))

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        points = _as_2d_float(x, "x")
        log_variance, effect_weights, power_weights = self._unpack(parameters)
        total_variance = np.exp(log_variance)
        bases = self._base_matrices(points, points)
        calibrated = tuple(
            self._calibrated(base, weights) for base, weights in zip(bases, power_weights)
        )
        effects = [calibrated[0], calibrated[1]]
        if self.include_interaction:
            effects.append(calibrated[0] * calibrated[1])
        mixture = sum(weight * effect for weight, effect in zip(effect_weights, effects))
        output = [total_variance * mixture]
        for index in range(1, len(effects)):
            output.append(total_variance * effect_weights[index] * (effects[index] - mixture))
        for view in range(2):
            for power_index in range(1, len(self.powers)):
                d_calibrated = power_weights[view][power_index] * (
                    np.power(bases[view], self.powers[power_index]) - calibrated[view]
                )
                if view == 0:
                    d_mixture = effect_weights[0] * d_calibrated
                    if self.include_interaction:
                        d_mixture += effect_weights[2] * d_calibrated * calibrated[1]
                else:
                    d_mixture = effect_weights[1] * d_calibrated
                    if self.include_interaction:
                        d_mixture += effect_weights[2] * calibrated[0] * d_calibrated
                output.append(total_variance * d_mixture)
        return np.stack(output)

    def component_variances(self, parameters: ArrayLike) -> dict[str, float]:
        log_variance, effect_weights, _ = self._unpack(parameters)
        total_variance = np.exp(log_variance)
        return {
            name: float(total_variance * weight)
            for name, weight in zip(self.effect_names, effect_weights)
        }

    def calibration_weights(self, parameters: ArrayLike) -> dict[str, dict[int, float]]:
        _, _, weights = self._unpack(parameters)
        return {
            component.name: {
                power: float(weight) for power, weight in zip(self.powers, view_weights)
            }
            for component, view_weights in zip(self.components, weights)
        }


class ExponentialCalibratedKernel(Kernel):
    """Two-view additive kernel with continuous PSD similarity temperatures."""

    def __init__(
        self,
        first: KernelComponent,
        second: KernelComponent,
        *,
        temperature_penalty: float = 0.0,
        max_temperature: float = 3.0,
    ) -> None:
        self.components = (first, second)
        if first.name == second.name:
            raise ValueError("component names must be unique")
        for component in self.components:
            if component.kernel.parameter_names != ("log_variance",):
                raise ValueError(
                    "ExponentialCalibratedKernel requires unit-scale kernels "
                    "with only a log_variance parameter"
                )
        if temperature_penalty < 0.0:
            raise ValueError("temperature_penalty must be nonnegative")
        if max_temperature <= 0.0:
            raise ValueError("max_temperature must be positive")
        self.temperature_penalty = float(temperature_penalty)
        self.max_temperature = float(max_temperature)
        self.parameter_names = (
            "log_total_variance",
            f"mixture__{second.name}_logit",
            f"{first.name}__log_temperature",
            f"{second.name}__log_temperature",
        )
        self.parameter_bounds = (
            (-7.0, 3.0),
            (-7.0, 7.0),
            (-7.0, float(np.log(max_temperature))),
            (-7.0, float(np.log(max_temperature))),
        )

    @staticmethod
    def _weights(logit: float) -> np.ndarray:
        second = 1.0 / (1.0 + np.exp(-logit))
        return np.array([1.0 - second, second])

    @staticmethod
    def _transform(base: np.ndarray, temperature: float) -> np.ndarray:
        if temperature < 1e-3:
            return base + 0.5 * temperature * (base * base - base)
        return np.expm1(temperature * base) / np.expm1(temperature)

    @staticmethod
    def _log_temperature_derivative(base: np.ndarray, temperature: float) -> np.ndarray:
        if temperature < 1e-3:
            return 0.5 * temperature * (base * base - base)
        numerator = base * np.exp(temperature * base) * np.expm1(temperature) - np.expm1(
            temperature * base
        ) * np.exp(temperature)
        return temperature * numerator / np.expm1(temperature) ** 2

    def _unpack(self, parameters: ArrayLike):
        values = self.validate_parameters(parameters)
        return (
            values[0],
            self._weights(values[1]),
            np.exp(values[2:4]),
        )

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        del log_lengthscale
        return np.array([log_variance, 0.0, np.log(0.1), np.log(0.1)])

    def _base_matrices(self, left: np.ndarray, right: np.ndarray):
        return tuple(
            component.kernel.matrix(
                component.select(left), component.select(right), np.array([0.0])
            )
            for component in self.components
        )

    def effect_matrices(
        self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike
    ) -> dict[str, np.ndarray]:
        left, right = _validate_pair(x1, x2)
        _, _, temperatures = self._unpack(parameters)
        bases = self._base_matrices(left, right)
        return {
            component.name: self._transform(base, temperature)
            for component, base, temperature in zip(self.components, bases, temperatures)
        }

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        log_variance, weights, _ = self._unpack(parameters)
        effects = self.effect_matrices(x1, x2, parameters)
        mixture = sum(
            weight * effects[component.name] for weight, component in zip(weights, self.components)
        )
        return np.exp(log_variance) * mixture

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        points = _as_2d_float(x, "x")
        log_variance, weights, temperatures = self._unpack(parameters)
        total_variance = np.exp(log_variance)
        bases = self._base_matrices(points, points)
        calibrated = tuple(
            self._transform(base, temperature) for base, temperature in zip(bases, temperatures)
        )
        mixture = weights[0] * calibrated[0] + weights[1] * calibrated[1]
        output = [
            total_variance * mixture,
            total_variance * weights[1] * (calibrated[1] - mixture),
        ]
        for weight, base, temperature in zip(weights, bases, temperatures):
            output.append(
                total_variance * weight * self._log_temperature_derivative(base, temperature)
            )
        return np.stack(output)

    def penalty(self, parameters: ArrayLike) -> float:
        _, _, temperatures = self._unpack(parameters)
        return self.temperature_penalty * float(temperatures @ temperatures)

    def component_variances(self, parameters: ArrayLike) -> dict[str, float]:
        log_variance, weights, _ = self._unpack(parameters)
        total_variance = np.exp(log_variance)
        return {
            component.name: float(total_variance * weight)
            for component, weight in zip(self.components, weights)
        }

    def calibration_temperatures(self, parameters: ArrayLike) -> dict[str, float]:
        _, _, temperatures = self._unpack(parameters)
        return {
            component.name: float(temperature)
            for component, temperature in zip(self.components, temperatures)
        }


@dataclass(frozen=True)
class RBFKernel(Kernel):
    """Squared-exponential covariance with log variance and lengthscale."""

    parameter_names = ("log_variance", "log_lengthscale")
    parameter_bounds = ((-7.0, 3.0), (-5.0, 1.0))

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        return np.array([log_variance, log_lengthscale], dtype=float)

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        left, right = _validate_pair(x1, x2)
        log_variance, log_lengthscale = self.validate_parameters(parameters)
        squared_distance = _squared_distances(left, right)
        return np.exp(log_variance) * np.exp(
            -0.5 * squared_distance / np.exp(2.0 * log_lengthscale)
        )

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        points = _as_2d_float(x, "x")
        values = self.validate_parameters(parameters)
        squared_distance = _squared_distances(points, points)
        lengthscale_squared = np.exp(2.0 * values[1])
        # Reuse these distances for both K and its lengthscale derivative.
        covariance = np.exp(values[0]) * np.exp(-0.5 * squared_distance / lengthscale_squared)
        return np.stack((covariance, covariance * squared_distance / lengthscale_squared))


@dataclass(frozen=True)
class MaternKernel(Kernel):
    """Matérn covariance for ``nu`` equal to 1/2, 3/2, or 5/2."""

    nu: float = 1.5
    parameter_names = ("log_variance", "log_lengthscale")
    parameter_bounds = ((-7.0, 3.0), (-5.0, 1.0))

    def __post_init__(self) -> None:
        if self.nu not in {0.5, 1.5, 2.5}:
            raise ValueError("nu must be one of 0.5, 1.5, or 2.5")

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        return np.array([log_variance, log_lengthscale], dtype=float)

    def _scaled_distance(
        self, x1: np.ndarray, x2: np.ndarray, log_lengthscale: float
    ) -> np.ndarray:
        distance = np.sqrt(_squared_distances(x1, x2))
        return np.sqrt(2.0 * self.nu) * distance / np.exp(log_lengthscale)

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        left, right = _validate_pair(x1, x2)
        log_variance, log_lengthscale = self.validate_parameters(parameters)
        z = self._scaled_distance(left, right, log_lengthscale)
        if self.nu == 0.5:
            correlation = np.exp(-z)
        elif self.nu == 1.5:
            correlation = (1.0 + z) * np.exp(-z)
        else:
            correlation = (1.0 + z + z * z / 3.0) * np.exp(-z)
        return np.exp(log_variance) * correlation

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        points = _as_2d_float(x, "x")
        values = self.validate_parameters(parameters)
        covariance = self.matrix(points, points, values)
        z = self._scaled_distance(points, points, values[1])
        variance = np.exp(values[0])
        if self.nu == 0.5:
            lengthscale_derivative = covariance * z
        elif self.nu == 1.5:
            lengthscale_derivative = variance * z * z * np.exp(-z)
        else:
            lengthscale_derivative = variance * z * z * (1.0 + z) * np.exp(-z) / 3.0
        return np.stack((covariance, lengthscale_derivative))


@dataclass(frozen=True)
class TanimotoKernel(Kernel):
    """Tanimoto covariance for nonnegative fingerprint/count vectors."""

    parameter_names = ("log_variance",)
    parameter_bounds = ((-7.0, 3.0),)

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        del log_lengthscale
        return np.array([log_variance], dtype=float)

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        left, right = _validate_pair(x1, x2)
        if np.any(left < 0.0) or np.any(right < 0.0):
            raise ValueError("TanimotoKernel requires nonnegative inputs")
        (log_variance,) = self.validate_parameters(parameters)
        dot = left @ right.T
        denominator = (
            np.sum(left * left, axis=1)[:, None] + np.sum(right * right, axis=1)[None, :] - dot
        )
        similarity = np.divide(
            dot,
            denominator,
            out=np.zeros_like(dot),
            where=denominator > 0.0,
        )
        # The conventional similarity of two empty fingerprints is one.
        similarity[denominator == 0.0] = 1.0
        return np.exp(log_variance) * similarity

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        covariance = self.matrix(x, x, parameters)
        return covariance[None, :, :]


@dataclass(frozen=True)
class CosineKernel(Kernel):
    """Normalized linear covariance for dense representation vectors."""

    epsilon: float = 1e-12
    parameter_names = ("log_variance",)
    parameter_bounds = ((-7.0, 3.0),)

    def __post_init__(self) -> None:
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")

    def initial_parameters(self, log_variance: float, log_lengthscale: float) -> np.ndarray:
        del log_lengthscale
        return np.array([log_variance], dtype=float)

    def matrix(self, x1: ArrayLike, x2: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        left, right = _validate_pair(x1, x2)
        (log_variance,) = self.validate_parameters(parameters)
        left_norm = np.linalg.norm(left, axis=1, keepdims=True)
        right_norm = np.linalg.norm(right, axis=1, keepdims=True)
        left_normalized = np.divide(
            left,
            left_norm,
            out=np.zeros_like(left),
            where=left_norm > self.epsilon,
        )
        right_normalized = np.divide(
            right,
            right_norm,
            out=np.zeros_like(right),
            where=right_norm > self.epsilon,
        )
        return np.exp(log_variance) * (left_normalized @ right_normalized.T)

    def derivatives(self, x: ArrayLike, parameters: ArrayLike) -> np.ndarray:
        covariance = self.matrix(x, x, parameters)
        return covariance[None, :, :]
