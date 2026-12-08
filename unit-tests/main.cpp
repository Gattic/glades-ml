// Copyright 2026 Robert Carneiro, Derek Meer, Matthew Tabak, Eric Lujan
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#include "main.h"
#include "Backend/Machine Learning/nn-test.h"
#include "Backend/Machine Learning/nn-cv-test.h"
#include "Backend/Machine Learning/nn-save-load-test.h"
#include "Backend/Machine Learning/nn-mixed-precision-test.h"
#include "Backend/Machine Learning/nn-benchmarks.h"
#include "Backend/Machine Learning/transformer-gpu-bench.h"
#include "Backend/Machine Learning/transformer-verification-test.h"
#include "Backend/Machine Learning/pca-test.h"
#include "Backend/Machine Learning/kmeans-test.h"
#include "Backend/Machine Learning/bayes-test.h"
#include "Backend/Machine Learning/bayes-optimizer-test.h"
#include "Backend/Machine Learning/ohe-test.h"
#include "Backend/Machine Learning/mapped-dataset-test.h"
#include "Backend/Machine Learning/transformer-serving-layer-test.h"
#include "Backend/Machine Learning/prop-fuzz-test.h"
#include "Backend/Machine Learning/parallel-test.h"
#include "Backend/Machine Learning/ddp-test.h"
#include "Backend/Machine Learning/transformer-improvements-test.h"
#ifdef GLADES_HAVE_CUDA
#include "Backend/Machine Learning/gpu-training-test.h"
#endif
#include "Backend/Machine Learning/cnn-test.h"
#include "Backend/Machine Learning/qnn-test.h"
#include "Backend/Machine Learning/qnn-ext-test.h"
#include "Backend/Machine Learning/garch-test.h"
#include "Backend/Machine Learning/egarch-test.h"
#include "Backend/Machine Learning/gan-test.h"
#include "Backend/Machine Learning/hyperparameter-tuner-test.h"
#include "Backend/Machine Learning/atlas-test.h"
#include "Backend/Machine Learning/atlas-bench.h"
#include "Backend/Machine Learning/atlas-alt-bench.h"
#include "Backend/Machine Learning/vesta-test.h"
#include "Backend/Machine Learning/helios-test.h"
#include "Backend/Machine Learning/chiron-test.h"
#include "Backend/Machine Learning/chiron-rank-cause-test.h"
#include "Backend/Machine Learning/chiron-orbit-test.h"
#include "Backend/Machine Learning/chiron-vitals-test.h"
#include "Backend/Machine Learning/chiron-model-test.h"
#include "Backend/Machine Learning/chiron-generate-test.h"
#include "Backend/Machine Learning/sfcka-test.h"
#include "Backend/Machine Learning/transformer-gradient-test.h"
#include "Backend/Machine Learning/simd-parity-test.h"
#include "Backend/Machine Learning/sfa-parity-test.h"
#include "Backend/Machine Learning/sfa-bench-test.h"
#include "Backend/Machine Learning/sampling-test.h"
#include "Backend/Machine Learning/attention-backward-test.h"
#include "Backend/Machine Learning/transformer-ops-test.h"
#include "Backend/Machine Learning/transformer-kernels-test.h"
#include "Backend/Machine Learning/numerical-edge-test.h"
#include <vector>

int main(int argc, char* argv[])
{
	// For random numbers
	srand(time(NULL));

	if (argc == 1)
	{
	    NNUnitTest();
	    NNRecurrentUnitTest();
	    NNTransformerUnitTest();
	    TransformerVerificationUnitTest();
	    TransformerServingLayerUnitTest();
	    TransformerGpuSessionParityUnitTest();
	    PCAUnitTest();
	    KMeansUnitTest();
	    BayesUnitTest();
	    BayesOptimizerUnitTest();
	    BayesOptimizerMultiDimTest();
	    OHEUnitTest();
	    MappedDatasetUnitTest();
	    NNMixedPrecisionUnitTest();
	    DDPUnitTest();
	    GARCHUnitTest();
	    EGARCHUnitTest();
	    FFTUnitTest();
	    FisherTransformUnitTest();
	    KellyUnitTest();
	    QPSolverUnitTest();
	}
	else if (argc > 1)
	{
	    if (strcmp(argv[1], "nn") == 0)
	    {
		NNUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "nn-recurrent") == 0)
	    {
		NNRecurrentUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "nn-transformer") == 0)
	    {
		NNTransformerUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "transformer-verification") == 0 ||
	             strcmp(argv[1], "transformer-verify") == 0 ||
	             strcmp(argv[1], "tverify") == 0)
	    {
		TransformerVerificationUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "transformer-serving") == 0 ||
	             strcmp(argv[1], "transformer-serving-layer") == 0 ||
	             strcmp(argv[1], "serving") == 0)
	    {
		TransformerServingLayerUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "nn-bench") == 0)
	    {
		NNBenchmarks(argc, argv);
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "transformer-gpu-bench") == 0 || strcmp(argv[1], "tgpu-bench") == 0)
	    {
		TransformerGpuBenchmark(argc, argv);
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "pca") == 0)
	    {
		PCAUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "kmeans") == 0)
	    {
		KMeansUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "bayes") == 0)
	    {
		BayesUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "bayes-optimizer") == 0)
	    {
		BayesOptimizerUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "bayes-optimizer-nd") == 0)
	    {
		BayesOptimizerMultiDimTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "ohe") == 0)
	    {
		OHEUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "mapped") == 0)
	    {
		MappedDatasetUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "cv") == 0)
	    {
		NNCVUnitTestValidation();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "save-load") == 0)
	    {
		NNSaveLoadUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "nn-mixed-precision") == 0 || strcmp(argv[1], "nn-mp") == 0)
	    {
		NNMixedPrecisionUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "prop-fuzz") == 0)
	    {
		PropFuzzUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "parallel") == 0)
	    {
		ParallelUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "ddp") == 0)
	    {
		DDPUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "transformer-improvements") == 0 || strcmp(argv[1], "ti") == 0)
	    {
		TransformerImprovementsUnitTest();
#ifdef GLADES_HAVE_CUDA
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "gpu-training") == 0)
	    {
		GpuTrainingUnitTest();
#endif
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "cnn") == 0)
	    {
		NNCNNUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "cnn-mnist") == 0)
	    {
		NNCNNMNISTUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "qnn") == 0)
	    {
	    {
		QNNUnitTest();
		QNNExtUnitTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "qnn-ext") == 0)
	    {
		QNNExtUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "garch") == 0)
	    {
		GARCHUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "egarch") == 0)
	    {
		EGARCHUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "gan") == 0)
	    {
		GANUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "search-space") == 0)
	    {
		SearchSpaceUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "hp-tuner") == 0)
	    {
		HyperparameterTunerUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "bayes-lr") == 0)
	    {
		BayesianLRScheduleTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "hp-tuner-full") == 0)
	    {
		HyperparameterTunerFullLoopTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas") == 0)
	    {
		ATLASUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-controller") == 0)
	    {
		ATLASControllerUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-gpu-nan") == 0)
	    {
		ATLASGpuNaNTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-helm-micro") == 0)
	    {
		ATLASHelmMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-echo-core") == 0)
	    {
		ATLASECHOCoreUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-echo-parity") == 0)
	    {
		ATLASECHOParityTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-echo-micro") == 0)
	    {
		ATLASECHOMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-bimap-micro") == 0)
	    {
		ATLASBiMAPMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-bimap-parity") == 0)
	    {
		ATLASBiMAPParityTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-matra-core") == 0)
	    {
		ATLASMATRACoreUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-matra-parity") == 0)
	    {
		ATLASMATRAParityTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-argos-core") == 0)
	    {
		ATLASARGOSCoreUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-argos-parity") == 0)
	    {
		ATLASARGOSParityTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-kron-micro") == 0)
	    {
		ATLASKronMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-muon-micro") == 0)
	    {
		ATLASMuonMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-pact-micro") == 0)
	    {
		ATLASPACTMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-racer-micro") == 0)
	    {
		ATLASRACERMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-groupadam-micro") == 0)
	    {
		ATLASGroupAdamMicroBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-pact-core") == 0)
	    {
		ATLASPACTCoreUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-racer-core") == 0)
	    {
		ATLASRACERCoreUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-kron-core") == 0)
	    {
		ATLASKronCoreUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-muon-core") == 0)
	    {
		ATLASMuonCoreUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-bench") == 0)
	    {
		ATLASBenchmark(argc, argv);
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "atlas-alt-bench") == 0)
	    {
		ATLASAltBenchmark(argc, argv);
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta") == 0)
	    {
		VESTAUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "helios") == 0)
	    {
		HELIOSUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-token-count") == 0)
	    {
		CHIRONTokenLmMetricCountTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron") == 0)
	    {
		CHIRONUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-rank-cause") == 0)
	    {
		ChironRankCauseUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-sira") == 0 || strcmp(argv[1], "sira") == 0)
	    {
	    {
		CHIRONSiraConfigDefaultsTest();
		CHIRONSiraDisabledParityTest();
		CHIRONSiraDiagnosticsTest();
		CHIRONSiraEnabledMathTest();
		CHIRONSiraTrainingLossTest();
		CHIRONPhsConfigDefaultsTest();
		CHIRONPhsDisabledParityTest();
		CHIRONPhsDiagnosticsMathTest();
		CHIRONPhsEmaTest();
		CHIRONPtocConfigDefaultsTest();
		CHIRONPtocDisabledParityTest();
		CHIRONPtocDiagnosticsMathTest();
		CHIRONQClampMathTest();
		CHIRONQClampEdgeTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-phs") == 0 || strcmp(argv[1], "phs") == 0)
	    {
	    {
		CHIRONPhsConfigDefaultsTest();
		CHIRONPhsDisabledParityTest();
		CHIRONPhsDiagnosticsMathTest();
		CHIRONPhsEmaTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-ptoc") == 0 || strcmp(argv[1], "ptoc") == 0)
	    {
	    {
		CHIRONPtocConfigDefaultsTest();
		CHIRONPtocDisabledParityTest();
		CHIRONPtocDiagnosticsMathTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-qclamp") == 0 || strcmp(argv[1], "qclamp") == 0)
	    {
	    {
		CHIRONQClampMathTest();
		CHIRONQClampEdgeTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-agc") == 0 || strcmp(argv[1], "agc") == 0)
	    {
	    {
		CHIRONAgcClampTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-gc") == 0 || strcmp(argv[1], "gc") == 0)
	    {
	    {
		CHIRONGradCentralizeTest();
		CHIRONGradCentralizeBf16Test();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-relnbound") == 0 || strcmp(argv[1], "relnbound") == 0)
	    {
	    {
		CHIRONRelnBackwardBoundedTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-reanchor") == 0 || strcmp(argv[1], "reanchor") == 0)
	    {
	    {
		CHIRONRelnReanchorTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-drift") == 0 || strcmp(argv[1], "drift") == 0)
	    {
	    {
		CHIRONDriftGradCheckTest();
		CHIRONDriftCpuGpuParityTest();
		CHIRONDriftReversibilityTest();
		CHIRONDriftBackwardParityTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-rot") == 0 || strcmp(argv[1], "rot") == 0)
	    {
	    {
		CHIRONRotCpuTest();
		CHIRONRotGpuParityTest();
		CHIRONRotBackwardParityTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-whisc") == 0 || strcmp(argv[1], "whisc") == 0)
	    {
	    {
		WhiSCScaleCpuTest();
		WhiSCStatsCpuTest();
		WhiSCGpuParityTest();
		WhiSCBackwardParityTest();
		WhiSCFoldBackwardParityTest();
		WhiSCInvWalkBackwardParityTest();
		CHIRONWhiscFuseRelnParityTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-pied") == 0 || strcmp(argv[1], "pied") == 0)
	    {
	    {
		CHIRONPiedMaskCpuTest();
		CHIRONPiedCommitInverseCpuTest();
		CHIRONPiedGpuParityTest();
		CHIRONPiedDualPParityTest();
		CHIRONPiedDyDualParityTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-gqa-ffn") == 0 || strcmp(argv[1], "gqa-ffn") == 0)
	    {
	    {
		CHIRONGqaTiledTest();
		CHIRONFfnShearTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-vitals") == 0 || strcmp(argv[1], "vitals") == 0)
	    {
		CHIRONVitalsUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-orbit") == 0 || strcmp(argv[1], "orbit") == 0)
	    {
		CHIRONOrbitUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-orbit-bench") == 0 || strcmp(argv[1], "orbit-bench") == 0)
	    {
		CHIRONOrbitBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-pact") == 0 || strcmp(argv[1], "pact") == 0)
	    {
	    {
		CHIRONPactRefMathTest();
		CHIRONPactDampSigmaParityTest();
		CHIRONPactCommitParityTest();
		CHIRONPactFieldParityTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-echo") == 0 || strcmp(argv[1], "echo") == 0)
	    {
	    {
		CHIRONEchoStatsCpuTest();
		CHIRONEchoGradFDCpuTest();
		CHIRONEchoE2CpuTest();
		CHIRONEchoGpuParityTest();
		CHIRONEchoZlossZeroCoefBitParityTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-echo-cpu") == 0)
	    {
	    {
		// GPU-free subset (run while the GPU is occupied by training).
		CHIRONEchoStatsCpuTest();
		CHIRONEchoGradFDCpuTest();
		CHIRONEchoE2CpuTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-crm") == 0 || strcmp(argv[1], "crm") == 0)
	    {
	    {
		CHIRONCrmCpuMathTest();
		CHIRONCrmGpuParityTest();
		CHIRONCrmZeroCoefBitParityTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-crm-cpu") == 0)
	    {
		CHIRONCrmCpuMathTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-model") == 0)
	    {
		CHIRONModelUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-generate-cpu") == 0)
	    {
		CHIRONGenerateCpuUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-generate") == 0)
	    {
		CHIRONGenerateUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-spectral") == 0 || strcmp(argv[1], "spectral") == 0)
	    {
	    {
		CHIRONSpectralNormTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-sam") == 0 || strcmp(argv[1], "sam") == 0)
	    {
	    {
		CHIRONSamTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-castelim") == 0 || strcmp(argv[1], "castelim") == 0)
	    {
	    {
		CHIRONRelnDualMirrorTest();
		CHIRONDwconvDualMirrorTest();
		CHIRONInnerVOTest();
		CHIRONGradGroupClampTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "chiron-bench") == 0)
	    {
		CHIRONBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep") == 0)
	    {
		VESTASweepBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-v2") == 0)
	    {
		VESTASweepV2Benchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-lp") == 0)
	    {
		VESTASweepLambdaPerpExtended();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-mom") == 0)
	    {
		VESTASweepMomentumCompare();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-ablation") == 0)
	    {
		VESTASweepAblationCompare();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-scale") == 0)
	    {
		VESTASweepScaleLadder();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-scale-push") == 0)
	    {
		VESTASweepScalePush();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-raw") == 0)
	    {
		VESTASweepRawMomentumLongHorizon();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-plain-raw") == 0)
	    {
		VESTASweepPlainRawAtScale();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-scale-gpu") == 0)
	    {
		VESTASweepScaleGpu();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-lp-scale") == 0)
	    {
		VESTASweepLpAtScale();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-long-sched") == 0)
	    {
		VESTASweepLongHorizonSchedule();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-same-mem") == 0)
	    {
		VESTASweepSameMemory();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-rank") == 0)
	    {
		VESTASweepRankAtScale();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-ultra") == 0)
	    {
		VESTASweepScaleUltra();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-sweep-mega") == 0)
	    {
		VESTASweepScaleMega();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-profile-bench") == 0)
	    {
		VESTAProfileBench();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-profile-bench-long") == 0)
	    {
		VESTAProfileBenchLong();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-refresh-bench") == 0)
	    {
		VESTAGpuRefreshBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "vesta-step-bench") == 0)
	    {
		VESTAGpuStepBenchmark();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "fft") == 0)
	    {
		FFTUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "fisher") == 0)
	    {
		FisherTransformUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "kelly") == 0)
	    {
		KellyUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "qp") == 0)
	    {
		QPSolverUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "transformer-grad") == 0)
	    {
		TransformerGradientUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "simd-parity") == 0)
	    {
		SIMDParityUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "sfa-parity") == 0)
	    {
		SFAParityUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "sfa-defect-parity") == 0)
	    {
		SFADefectParityUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "sfa-bench") == 0)
	    {
		SFABenchUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "sampling") == 0)
	    {
		SamplingUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "attention-bwd") == 0)
	    {
		AttentionBackwardUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "transformer-ops") == 0)
	    {
		TransformerOpsUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "transformer-kernels") == 0)
	    {
		TransformerKernelsUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "numerical-edge") == 0)
	    {
		NumericalEdgeUnitTest();
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "sfcka") == 0)
	    {
	    {
		FFTUnitTest();
		FisherTransformUnitTest();
		KellyUnitTest();
		QPSolverUnitTest();
	    }
	    goto dispatch_done;
	    }
	    if (strcmp(argv[1], "nnall") == 0)
	    {
        {
		    OHEUnitTest();
		    MappedDatasetUnitTest();
		    NNUnitTest();
		    NNRecurrentUnitTest();
		    NNTransformerUnitTest();
		    TransformerVerificationUnitTest();
		    TransformerServingLayerUnitTest();

		    // Run a fixed benchmark configuration when invoked via `nnall`.
		    // (Avoid forwarding `argc/argv` from the unit-test runner.)
		    const char* bench_args[] = {
			"nn-bench",
			"--dataset", "datasets/rnn.csv",
			"--epochs", "200",
			"--hidden", "8",
			"--repeats", "3",
			"--lr", "0.05",
			"--lr-schedule", "step",
			"--step-size", "50",
			"--gamma", "0.5",
			"--clip-norm", "5",
		    };
		    const int bench_argc = (int)(sizeof(bench_args) / sizeof(bench_args[0]));

		    std::vector<char*> bench_argv(bench_argc, (char*)0);
		    for (int i = 0; i < bench_argc; ++i)
			    bench_argv[i] = strdup(bench_args[i]);

		    NNBenchmarks(bench_argc, &bench_argv[0]);

		    for (int i = 0; i < bench_argc; ++i)
			    free(bench_argv[i]);

		    const char* transformer_bench_args[] = {
			"transformer-gpu-bench",
			"--repeats", "1",
			"--epochs", "1",
			"--train-seqs", "2",
			"--seq-len", "8",
			"--infer-prompt", "8",
			"--infer-steps", "8",
			"--dmodel", "16",
			"--dff", "32",
			"--layers", "1",
			"--heads", "4",
			"--kv-heads", "2",
			"--vocab", "33",
		    };
		    const int transformer_bench_argc = (int)(sizeof(transformer_bench_args) / sizeof(transformer_bench_args[0]));

		    std::vector<char*> transformer_bench_argv(transformer_bench_argc, (char*)0);
		    for (int i = 0; i < transformer_bench_argc; ++i)
			    transformer_bench_argv[i] = strdup(transformer_bench_args[i]);

		    TransformerGpuBenchmark(transformer_bench_argc, &transformer_bench_argv[0]);

		    for (int i = 0; i < transformer_bench_argc; ++i)
			    free(transformer_bench_argv[i]);

		    NNSaveLoadUnitTest();
		    NNMixedPrecisionUnitTest();
		    PropFuzzUnitTest();
		    ParallelUnitTest();
		    DDPUnitTest();
		    TransformerImprovementsUnitTest();
		    TransformerGradientUnitTest();
		    NNCNNUnitTest();
		    QNNUnitTest();
		    QNNExtUnitTest();
        }
	    goto dispatch_done;
	    }
		printf("Invalid test: %s\n", argv[1]);
	    dispatch_done:
	    ;
	}

	printf("========================\n");
	printf("| Unit Tests Completed |\n");
	printf("========================\n");

	return EXIT_SUCCESS;
}
