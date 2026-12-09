"""KDBoost: kernel-structured distributional boosting."""

from .estimators import KDBoostClassifier, KDBoostRegressor

from .correlated_fisher_spatial import CorrelatedNaturalGradientRegressor
from .kernel_diagnostics import (
    center_kernel,
    kernel_fisher_diagnostics,
    spectral_kernel_diagnostics,
)
from .representation_testing import restricted_representation_score_test
from .multivariate_gaussian import (
    MultivariateGaussianEngine,
    MultivariateGaussianBoostRegressor,
    fit_output_covariances,
)
from .waveform_kernel import (
    NoiseWeightedWaveformKernel,
    SpectralWaveformRBFKernel,
    PhaseInvariantWaveformOverlapKernel,
)
from .low_rank_gaussian import RankOneGaussianBoostRegressor, fit_rank_one_covariance
from .shrunk_correlation_gaussian import (
    ShrunkCorrelationGaussianBoostRegressor,
    fit_scale_correlation_covariance,
    scale_correlation_covariance,
)
from .multioutput_gaussian import (
    DiagonalCoregionalization,
    DenseMultiOutputGaussianSolver,
    FullCoregionalization,
    LowRankCoregionalization,
    LowRankCovariance,
    LowRankGaussianBoostRegressor,
    RankSelectionResult,
    StructuredKroneckerGaussianSolver,
    covariance_correlation,
    effective_rank,
    predictive_blocks,
    select_rank_by_joint_nlpd,
)
from .multioutput_optimization import (
    LowRankCovarianceFit,
    fit_low_rank_covariance,
)
from .regularized_multioutput import RegularizedMultiOutputGaussianBoostRegressor
from .probabilistic_leaves import ProbabilisticLeafGaussianRefit, leaf_basis
from .latent_inference import (
    ExactGaussianInference,
    FisherLaplaceInference,
    LatentInference,
    LatentInferenceResult,
)
from .response_families import (
    BernoulliResponseFamily,
    FamilyInformation,
    FamilyScore,
    GaussianResponseFamily,
    ResponseFamily,
    StudentTResponseFamily,
)
from .binary_classification import FisherLaplaceBinaryClassifier
from .multiclass_classification import OneVsRestFisherLaplaceClassifier
from .multiclass_alternatives import (
    DirichletGaussianKDBoostClassifier,
    PairwiseFisherLaplaceClassifier,
)
from .native_softmax import (
    ExactSoftmaxLaplaceInference,
    NativeSoftmaxKDBoostClassifier,
    softmax_marginal_geometry,
    softmax_score_fisher,
)
from .student_t_mean_boosting import (
    FisherLaplaceDistributionalBoostRegressor,
    FisherLaplaceKernelGeometry,
    FisherLaplaceMeanBoostRegressor,
    MarginalMeanGeometry,
    MarginalScaleGeometry,
    fisher_laplace_mean_geometry,
    fisher_laplace_kernel_geometry,
    fisher_laplace_scale_geometry,
    optimize_fisher_laplace_kernel,
    profile_fisher_laplace_scale_geometry,
)
from .kernels import (
    AdditiveKernel,
    CalibratedInteractionKernel,
    CosineKernel,
    ExponentialCalibratedKernel,
    Kernel,
    KernelComponent,
    MaternKernel,
    MixtureKernel,
    RBFKernel,
    TanimotoKernel,
)

__all__ = [
    "KDBoostRegressor",
    "KDBoostClassifier",
    "RankOneGaussianBoostRegressor",
    "ShrunkCorrelationGaussianBoostRegressor",
    "fit_scale_correlation_covariance",
    "scale_correlation_covariance",
    "fit_rank_one_covariance",
    "DiagonalCoregionalization",
    "DenseMultiOutputGaussianSolver",
    "FullCoregionalization",
    "LowRankCoregionalization",
    "LowRankCovariance",
    "LowRankCovarianceFit",
    "LowRankGaussianBoostRegressor",
    "RankSelectionResult",
    "StructuredKroneckerGaussianSolver",
    "covariance_correlation",
    "effective_rank",
    "fit_low_rank_covariance",
    "predictive_blocks",
    "select_rank_by_joint_nlpd",
    "ProbabilisticLeafGaussianRefit",
    "leaf_basis",
    "MultivariateGaussianEngine",
    "MultivariateGaussianBoostRegressor",
    "SpectralWaveformRBFKernel",
    "PhaseInvariantWaveformOverlapKernel",
    "RegularizedMultiOutputGaussianBoostRegressor",
    "NoiseWeightedWaveformKernel",
    "fit_output_covariances",
    "AdditiveKernel",
    "CalibratedInteractionKernel",
    "center_kernel",
    "CorrelatedNaturalGradientRegressor",
    "CosineKernel",
    "ExponentialCalibratedKernel",
    "ExactGaussianInference",
    "BernoulliResponseFamily",
    "FisherLaplaceBinaryClassifier",
    "OneVsRestFisherLaplaceClassifier",
    "PairwiseFisherLaplaceClassifier",
    "DirichletGaussianKDBoostClassifier",
    "ExactSoftmaxLaplaceInference",
    "NativeSoftmaxKDBoostClassifier",
    "softmax_marginal_geometry",
    "softmax_score_fisher",
    "FamilyInformation",
    "FamilyScore",
    "FisherLaplaceInference",
    "FisherLaplaceDistributionalBoostRegressor",
    "FisherLaplaceKernelGeometry",
    "FisherLaplaceMeanBoostRegressor",
    "fisher_laplace_mean_geometry",
    "fisher_laplace_kernel_geometry",
    "fisher_laplace_scale_geometry",
    "optimize_fisher_laplace_kernel",
    "profile_fisher_laplace_scale_geometry",
    "GaussianResponseFamily",
    "Kernel",
    "KernelComponent",
    "kernel_fisher_diagnostics",
    "MaternKernel",
    "MarginalMeanGeometry",
    "MarginalScaleGeometry",
    "MixtureKernel",
    "LatentInference",
    "LatentInferenceResult",
    "RBFKernel",
    "restricted_representation_score_test",
    "ResponseFamily",
    "StudentTResponseFamily",
    "TanimotoKernel",
    "spectral_kernel_diagnostics",
]
__version__ = "0.1.0.dev0"
