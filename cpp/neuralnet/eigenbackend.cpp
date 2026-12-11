#ifdef USE_EIGEN_BACKEND

/** Eigen3 backend.
 *
 * Only supports float32 computation with NHWC memory layout (at runtime and as input).
 */

//TODO someday - not sure how to make thread pool work with TensorMap. It works with Tensor, but TensorMap doesn't seem to have a device(...) method.
//#define EIGEN_USE_THREADS

#include "../neuralnet/nninterface.h"

#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/activations.h"

#include "../core/simpleallocator.h"
#include "../core/test.h"
#include "../neuralnet/debugprint.h"

//Define this to print out some of the intermediate values of the neural net
//#define DEBUG_INTERMEDIATE_VALUES

using namespace std;
using Eigen::Tensor;
using Eigen::TensorMap;

//Eigen doesn't seem to have a way to make a const tensor map out of a const float* ??
//So we have to cast away qualifiers to build it.
#pragma GCC diagnostic ignored "-Wcast-qual"

// Eigen tensors are stored in column-major order, so an NHWC memory layout is given by Tensor<4>(C,W,H,N).

#define SCALAR float
#define TENSOR2 Tensor<SCALAR, 2>
#define TENSOR3 Tensor<SCALAR, 3>
#define TENSOR4 Tensor<SCALAR, 4>
#define TENSORMAP2 TensorMap<Tensor<SCALAR, 2>>
#define TENSORMAP3 TensorMap<Tensor<SCALAR, 3>>
#define TENSORMAP4 TensorMap<Tensor<SCALAR, 4>>

#define CONSTTENSOR2 const Tensor<SCALAR, 2>
#define CONSTTENSOR3 const Tensor<SCALAR, 3>
#define CONSTTENSOR4 const Tensor<SCALAR, 4>
#define CONSTTENSORMAP2 const TensorMap<Tensor<SCALAR, 2>>
#define CONSTTENSORMAP3 const TensorMap<Tensor<SCALAR, 3>>
#define CONSTTENSORMAP4 const TensorMap<Tensor<SCALAR, 4>>


// Debugging -----------------------------------------------------------------------------------------------------------
// #define DEBUG true

template <typename T>
void printTensorShape(const string& name, const T* t) {
  auto d = t->dimensions();
  cout << name << " rank=" << d.size() << " - (";
  for (int i = 0; i < d.size(); i++) {
    cout << d[i] << ",";
  }
  cout << ")" << endl;
}

#if DEBUG
#define DSHAPE(n, x) printTensorShape(n,x)
#define DTENSOR(n, x) cout << n << *x << endl
#else
#define DSHAPE(n, x)
#define DTENSOR(n, x)
#endif

#ifdef DEBUG_INTERMEDIATE_VALUES
// Debug print helpers for the Eigen backend. Data is already on the host.
// 3D spatial: data is [N, S, C] (Eigen NHWC col-major), mask is [N, S].
static void eigenDebugPrint3D(const string& name, const float* data, int batchSize, int seqLen, int cSize, const float* mask) {
  DebugPrint::print3DSummary(name, data, batchSize, seqLen, cSize, "NSC", batchSize, seqLen, mask);
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print3DVerbose(name, data, batchSize, seqLen, cSize, "NSC");
#endif
}
// 2D non-spatial: data is [N, C].
static void eigenDebugPrint2D(const string& name, const float* data, int nSize, int cSize) {
  DebugPrint::print2DSummary(name, data, nSize, cSize);
#ifdef DEBUG_INTERMEDIATE_VALUES_VERBOSE
  DebugPrint::print2DVerbose(name, data, nSize, cSize);
#endif
}
#endif

// LoadedModel / ModelDesc ---------------------------------------------------------------------------------------------

struct LoadedModel {
  ModelDesc modelDesc;

  LoadedModel(const string& fileName, const string& expectedSha256) {
    ModelDesc::loadFromFileMaybeGZipped(fileName,modelDesc,expectedSha256);
  }

  LoadedModel() = delete;
  LoadedModel(const LoadedModel&) = delete;
  LoadedModel& operator=(const LoadedModel&) = delete;
};

LoadedModel* NeuralNet::loadModelFile(const string& file, const string& expectedSha256) {
  LoadedModel* loadedModel = new LoadedModel(file,expectedSha256);
  return loadedModel;
}

void NeuralNet::freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& NeuralNet::getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->modelDesc;
}


// Helpers --------------------------------------------------------------------------------------------------------------

static void computeMaskSum(CONSTTENSORMAP3* mask, float* maskSum) {
  for (int n = 0; n < mask->dimension(2); n++) {
    float s = 0.0f;
    for (int h = 0; h < mask->dimension(1); h++) {
      for (int w = 0; w < mask->dimension(0); w++) {
        s += (*mask)(w, h, n);
      }
    }
    maskSum[n] = s;
  }
}

// in NxHxWxC, bias NxC
static void addNCBiasInplace(TENSORMAP4* in, CONSTTENSORMAP2* bias) {
  assert(in->dimension(0) == bias->dimension(0) && in->dimension(3) == bias->dimension(1));
  for (int n = 0; n < in->dimension(3); n++) {
    for (int h = 0; h < in->dimension(2); h++) {
      for (int w = 0; w < in->dimension(1); w++) {
        for (int c = 0; c < in->dimension(0); c++) {
          (*in)(c,w,h,n) += (*bias)(c,n);
        }
      }
    }
  }
}

// in nhwc
// mask nhw
static void poolRowsGPool(CONSTTENSORMAP4* in, TENSORMAP2* out, CONSTTENSORMAP3* mask, const float* maskSum) {
  for (int n = 0; n < in->dimension(3); n++) {
    for (int c = 0; c < in->dimension(0); c++) {
      float s = 0.0f;
      float m = -1.0f;
      for (int h = 0; h < in->dimension(2); h++) {
        for (int w = 0; w < in->dimension(1); w++) {
          float x = (*in)(c, w, h, n);
          s += x;
          // Init to -1.0 above and + mask - 1.0 is because it will effectively make all padded space into -1.0
          // which is lower than the lowest value that any current activation function will produce.
          // so the max over all valid spaces will the same as the mask over all spaces including padding
          // We're relying on all padded space being equal to 0 because this gpool only ever follows a BN+Activate with a mask.
          float maskVal = (*mask)(w, h, n);
          m = max(m, x + (maskVal - 1.0f));
        }
      }
      float div = maskSum[n];
      float sqrtdiv = sqrt(div);
      float mean = s / div;
      (*out)(c, n) = mean;
      (*out)(c + in->dimension(0), n) = mean * (sqrtdiv - 14.0f) * 0.1f;
      (*out)(c + 2*in->dimension(0), n) = m;
    }
  }
}

static void poolRowsValueHead(CONSTTENSORMAP4* in, TENSORMAP2* out, const float* maskSum) {
  for (int n = 0; n < in->dimension(3); n++) {
    for (int c = 0; c < in->dimension(0); c++) {
      float s = 0.0f;
      for (int h = 0; h < in->dimension(2); h++) {
        for (int w = 0; w < in->dimension(1); w++) {
          float x = (*in)(c, w, h, n);
          s += x;
        }
      }
      float div = maskSum[n];
      float sqrtdiv = sqrt(div);
      float mean = s / div;
      (*out)(c, n) = mean;
      (*out)(c + in->dimension(0), n) = mean * (sqrtdiv - 14.0f) * 0.1f;
      (*out)(c + 2*in->dimension(0), n) = mean * ((sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f);
    }
  }
}

static size_t roundUpToMultiple(size_t size, size_t ofThis) {
  return (size + ofThis - 1) / ofThis * ofThis;
}

// --------------------------------------------------------------------------------------------------------------

struct Model;

struct ComputeContext {
  const int nnXLen;
  const int nnYLen;

  std::mutex cachedModelsMutex;
  std::map<std::string,std::shared_ptr<const Model>> cachedModels;
  std::map<std::string,int> cachedModelsRefCount;

  ComputeContext() = delete;
  ComputeContext(const ComputeContext&) = delete;
  ComputeContext& operator=(const ComputeContext&) = delete;

  ComputeContext(int nnX, int nnY)
    : nnXLen(nnX),
      nnYLen(nnY),
      cachedModelsMutex(),
      cachedModels(),
      cachedModelsRefCount()
  {}
  ~ComputeContext()
  {
    // This should only be freed after all the handles are freed
    assert(cachedModels.size() == 0);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct ComputeHandleInternal {
  //static constexpr int numEigenThreads = 2;
  //Eigen::ThreadPool threadPool;
  //Eigen::ThreadPoolDevice device;

  const int nnXLen;
  const int nnYLen;

  ComputeHandleInternal(const ComputeContext* ctx)
    :
    nnXLen(ctx->nnXLen),
    nnYLen(ctx->nnYLen)
  {}
  //KataGame fork (2026-11-03, abscls-ra93.3): a grid of its own, for the patch block's tokens.
  ComputeHandleInternal(int nnX, int nnY)
    :
    nnXLen(nnX),
    nnYLen(nnY)
  {}
};


//--------------------------------------------------------------

struct ScratchBuffers {

  const size_t batchXYBytes;
  const size_t batchBytes;

  SimpleAllocator<float*>* allocator;
  //KataGame fork (2026-11-03, abscls-ra93.3): false for a view of another's allocator (below), which frees nothing.
  const bool ownsAllocator;

  ScratchBuffers() = delete;
  ScratchBuffers(const ScratchBuffers&) = delete;
  ScratchBuffers& operator=(const ScratchBuffers&) = delete;

  //KataGame fork (2026-11-03, abscls-ra93.3): the buffers of a grid of nnXLen x nnYLen points (the patch block's
  //tokens), from the parent's allocator, for the parent's batch.
  ScratchBuffers(const ScratchBuffers& parent, int nnXLen, int nnYLen)
    : batchXYBytes(parent.batchBytes * nnXLen * nnYLen),
      batchBytes(parent.batchBytes),
      allocator(parent.allocator),
      ownsAllocator(false)
  {}

  ScratchBuffers(int maxBatchSize, int nnXLen, int nnYLen)
    : batchXYBytes((size_t)maxBatchSize * nnXLen * nnYLen * sizeof(float)),
      batchBytes((size_t)maxBatchSize * sizeof(float)),
      ownsAllocator(true)
  {
    std::function<float*(size_t)> allocateFunc = [this](size_t size) {
      return new float[size/sizeof(float)];
    };
    std::function<void(float*)> releaseFunc = [this](float* buf) noexcept {
      delete[] buf;
    };

    allocator = new SimpleAllocator<float*>(allocateFunc, releaseFunc);
  }
  ~ScratchBuffers() {
    if(ownsAllocator)
      delete allocator;
  }

  size_t getBufSizeXY(int channels) const {
    return channels * batchXYBytes;
  }
  size_t getBufSize(int channels) const {
    return channels * batchBytes;
  }

};

// Layers --------------------------------------------------------------------------------------------------------------

#ifdef ENCLOSURE_EIGEN_SIMD
//Enclosure fork (the WebAssembly bot, games/enclosure/wasm): the hot loops in 4-wide vectors (GCC/Clang vector types: v128 in
//WebAssembly). Eigen 3.4 has no WebAssembly SIMD, so its products and tensor expressions run one float at a time.
typedef float SimdF4 __attribute__((vector_size(16)));
static inline SimdF4 simdLoad(const float* p) { SimdF4 v; std::memcpy(&v, p, sizeof(v)); return v; }
static inline void simdStore(float* p, SimdF4 v) { std::memcpy(p, &v, sizeof(v)); }
//A true splat (v128.load32_splat). SimdF4{} + v would add 0.0 first, which the compiler must keep (-0 + 0 is +0).
static inline SimdF4 simdSplat(const float* p) { const float v = *p; return SimdF4{v, v, v, v}; }

//One block of a Winograd sub-tile's product: NV vectors of output channels (4 * NV channels from oc0) of NT tiles from
//t0 stay in registers through the sum over ic, which runs in order.
template <int NV, int NT>
static inline void winogradBlock(const float* w, const float* in, float* out, int inC, int outC, int oc0, int t0) {
  SimdF4 acc[NT][NV] = {};
  const float* wr = w + oc0;
  const float* x = in + (size_t)t0 * inC;
  for(int ic = 0; ic < inC; ic++, wr += outC) {
    SimdF4 wv[NV];
    for(int q = 0; q < NV; q++)
      wv[q] = simdLoad(wr + 4 * q);
    for(int t = 0; t < NT; t++) {
      const SimdF4 s = simdSplat(x + (size_t)t * inC + ic);
      for(int q = 0; q < NV; q++)
        acc[t][q] += wv[q] * s;
    }
  }
  for(int t = 0; t < NT; t++)
    for(int q = 0; q < NV; q++)
      simdStore(out + (size_t)(t0 + t) * outC + oc0 + 4 * q, acc[t][q]);
}

#ifndef ENCLOSURE_WINOGRAD_NV
#define ENCLOSURE_WINOGRAD_NV 4
#endif
#ifndef ENCLOSURE_WINOGRAD_NT
#define ENCLOSURE_WINOGRAD_NT 2
#endif
//One Winograd sub-tile's product: out[t][oc] = sum over ic of w[ic][oc] * in[t][ic], for nT tiles. outC is a multiple
//of 4 * ENCLOSURE_WINOGRAD_NV.
__attribute__((noinline)) static void winogradSubTileProduct(const float* w, const float* in, float* out, int inC, int outC, int nT) {
  constexpr int NV = ENCLOSURE_WINOGRAD_NV, NT = ENCLOSURE_WINOGRAD_NT;
  for(int oc0 = 0; oc0 < outC; oc0 += 4 * NV) {
    int t = 0;
    for(; t + NT <= nT; t += NT)
      winogradBlock<NV, NT>(w, in, out, inC, outC, oc0, t);
    for(; t < nT; t++)
      winogradBlock<NV, 1>(w, in, out, inC, outC, oc0, t);
  }
}

//A direct k x k convolution ("SAME" padding) that skips zero inputs, as V1's Lite (native/wasm/lite.cpp
//convolve_blocked): each point's nonzero input channels are listed once, and 4 * NV output channels stay in registers
//through the whole window sum. in is [point][ic], out [point][oc], w [tap][ic][oc] (tap = dy * k + dx). outC is a
//multiple of 4 * NV.
template <int NV>
static void directConvSparse(
  const float* in, float* out, const float* w, int inC, int outC, int xLen, int yLen, int k, bool accumulate,
  int16_t* nzIdx, float* nzVal, int* nzN
) {
  const int r = k / 2, numPoints = xLen * yLen;
  for(int p = 0; p < numPoints; p++) {
    const float* src = in + (size_t)p * inC;
    int m = 0;
    for(int ic = 0; ic < inC; ic++)
      if(src[ic] != 0.0f) { nzIdx[(size_t)p * inC + m] = (int16_t)ic; nzVal[(size_t)p * inC + m] = src[ic]; m++; }
    nzN[p] = m;
  }
  for(int p = 0; p < numPoints; p++) {
    const int y = p / xLen, x = p % xLen;
    float* o = out + (size_t)p * outC;
    for(int oc0 = 0; oc0 < outC; oc0 += 4 * NV) {
      SimdF4 acc[NV];
      for(int q = 0; q < NV; q++)
        acc[q] = accumulate ? simdLoad(o + oc0 + 4 * q) : SimdF4{};
      for(int dy = 0; dy < k; dy++) {
        const int yy = y + dy - r;
        if(yy < 0 || yy >= yLen) continue;
        for(int dx = 0; dx < k; dx++) {
          const int xx = x + dx - r;
          if(xx < 0 || xx >= xLen) continue;
          const int nb = yy * xLen + xx, m = nzN[nb];
          const int16_t* idx = nzIdx + (size_t)nb * inC;
          const float* val = nzVal + (size_t)nb * inC;
          const float* wk = w + (size_t)(dy * k + dx) * inC * outC + oc0;
          for(int t = 0; t < m; t++) {
            const SimdF4 s = simdSplat(val + t);
            const float* wr = wk + (size_t)idx[t] * outC;
            for(int q = 0; q < NV; q++)
              acc[q] += simdLoad(wr + 4 * q) * s;
          }
        }
      }
      for(int q = 0; q < NV; q++)
        simdStore(o + oc0 + 4 * q, acc[q]);
    }
  }
}

//Which 3x3 convolutions run directConvSparse: 0 none, 1 the trunk's input convolution (sparse binary planes), 2 all.
#ifndef ENCLOSURE_DIRECT_CONV
#define ENCLOSURE_DIRECT_CONV 0
#endif
#endif

// Convolution layer with zero-padding.
struct ConvLayer {
  const string name;
  const int convYSize;
  const int convXSize;
  const int inChannels;
  const int outChannels;
  const int nnXLen;
  const int nnYLen;

  TENSOR2 imagePatchKernel;
  TENSOR3 winogradKernel;
#ifdef ENCLOSURE_EIGEN_SIMD
  //A 1x1 convolution's weights as [ic][oc], for winogradSubTileProduct over the points; empty if not used.
  vector<float> pointwiseWeights;
  //The weights as [tap][ic][oc] when directConvSparse runs this convolution, else empty; its lists of nonzero inputs.
  vector<float> directWeights;
  mutable vector<int16_t> nzIdx;
  mutable vector<float> nzVal;
  mutable vector<int> nzN;
#endif

  int imagePatchSize;

  int numTilesX;
  int numTilesY;
  int inTileXYSize;
  int outTileXYSize;

  ConvLayer() = delete;
  ConvLayer(const ConvLayer&) = delete;
  ConvLayer& operator=(const ConvLayer&) = delete;

  //sparseInput: the input is the network's input planes (the trunk's first convolution).
  ConvLayer(const ConvLayerDesc& desc, int nnX, int nnY, bool sparseInput = false)
    : name(desc.name),
      convYSize(desc.convYSize),
      convXSize(desc.convXSize),
      inChannels(desc.inChannels),
      outChannels(desc.outChannels),
      nnXLen(nnX),
      nnYLen(nnY)
  {
    //Currently eigen impl doesn't support dilated convs
    int dilationY = desc.dilationY;
    int dilationX = desc.dilationX;

    if(dilationX != 1 || dilationY != 1)
      throw StringError("Eigen backend: Encountered convolution dilation factors other than 1, not supported");

    testAssert(convXSize % 2 == 1);
    testAssert(convYSize % 2 == 1);

#ifdef ENCLOSURE_EIGEN_SIMD
    if(convXSize == 3 && convYSize == 3 && outChannels % 32 == 0 &&
       (ENCLOSURE_DIRECT_CONV == 2 || (ENCLOSURE_DIRECT_CONV == 1 && sparseInput))) {
      const int k = 3;
      directWeights.resize((size_t)k * k * inChannels * outChannels);
      for(int oc = 0; oc < outChannels; oc++)
        for(int ic = 0; ic < inChannels; ic++)
          for(int t = 0; t < k * k; t++)
            directWeights[((size_t)t * inChannels + ic) * outChannels + oc] =
              desc.weights[((size_t)oc * inChannels + ic) * k * k + t];
      nzIdx.resize((size_t)nnXLen * nnYLen * inChannels);
      nzVal.resize((size_t)nnXLen * nnYLen * inChannels);
      nzN.resize((size_t)nnXLen * nnYLen);
    }
#else
    (void)sparseInput;
#endif

    if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      imagePatchSize = 0; //not used in this branch

      const int inTileXSize = 6;
      const int inTileYSize = 6;
      const int outTileXSize = convXSize == 5 ? 2 : 4;
      const int outTileYSize = convYSize == 5 ? 2 : 4;

      numTilesX = (nnXLen + outTileXSize - 1) / outTileXSize;
      numTilesY = (nnYLen + outTileYSize - 1) / outTileYSize;
      inTileXYSize = inTileXSize * inTileYSize;
      outTileXYSize = outTileXSize * outTileYSize;

      static constexpr int maxTileXSize = 6;
      static constexpr int maxTileYSize = 6;

      //INTILE_YSIZE, INTILE_XSIZE, ic, oc
      vector<float> transWeights(inTileXYSize * inChannels * outChannels);
      auto transform3x3_6 = [](float& a0, float& a1, float& a2, float& a3, float& a4, float& a5) {
        float z0 = a0; float z1 = a1; float z2 = a2;
        a0 = 0.25f * z0;
        a1 = (float)( (1.0 / 6.0) * (-z0 - z1 - z2) );
        a2 = (float)( (1.0 / 6.0) * (-z0 + z1 - z2) );
        a3 = (float)( (1.0 / 24.0) * (z0 + 2.0*z1 + 4.0*z2) );
        a4 = (float)( (1.0 / 24.0) * (z0 - 2.0*z1 + 4.0*z2) );
        a5 = 1.0f * z2;
      };
      auto transform5x5_6 = [](float& a0, float& a1, float& a2, float& a3, float& a4, float& a5) {
        float z0 = a0; float z1 = a1; float z2 = a2; float z3 = a3; float z4 = a4;
        a0 = 0.25f * z0;
        a1 = (float)( (1.0 / 6.0) * (-z0 - z1 - z2 - z3 - z4) );
        a2 = (float)( (1.0 / 6.0) * (-z0 + z1 - z2 + z3 - z4) );
        a3 = (float)( (1.0 / 24.0) * (z0 + 2.0*z1 + 4.0*z2 + 8.0*z3 + 16.0*z4) );
        a4 = (float)( (1.0 / 24.0) * (z0 - 2.0*z1 + 4.0*z2 - 8.0*z3 + 16.0*z4) );
        a5 = 1.0f * z4;
      };

      for(int oc = 0; oc < outChannels; oc++) {
        for(int ic = 0; ic < inChannels; ic++) {
          float tmp[maxTileYSize][maxTileXSize];
          for(int subY = 0; subY < convYSize; subY++) {
            for(int subX = 0; subX < convXSize; subX++) {
              if(oc < outChannels && ic < inChannels)
                tmp[subY][subX] = desc.weights[((oc * inChannels + ic) * convYSize + subY) * convXSize + subX];
              else
                tmp[subY][subX] = 0.0f;
            }
          }

          if(convXSize == 3) {
            for(int subY = 0; subY < convYSize; subY++)
              transform3x3_6(tmp[subY][0], tmp[subY][1], tmp[subY][2], tmp[subY][3], tmp[subY][4], tmp[subY][5]);
          }
          else if(convXSize == 5) {
            for(int subY = 0; subY < convYSize; subY++)
              transform5x5_6(tmp[subY][0], tmp[subY][1], tmp[subY][2], tmp[subY][3], tmp[subY][4], tmp[subY][5]);
          }

          if(convYSize == 3) {
            for(int subX = 0; subX < inTileXSize; subX++)
              transform3x3_6(tmp[0][subX], tmp[1][subX], tmp[2][subX], tmp[3][subX], tmp[4][subX], tmp[5][subX]);
          }
          else if(convYSize == 5) {
            for(int subX = 0; subX < inTileXSize; subX++)
              transform5x5_6(tmp[0][subX], tmp[1][subX], tmp[2][subX], tmp[3][subX], tmp[4][subX], tmp[5][subX]);
          }

          for(int subY = 0; subY < inTileYSize; subY++) {
            for(int subX = 0; subX < inTileXSize; subX++) {
              transWeights[((subY*inTileXSize + subX)*inChannels + ic)*outChannels + oc] = tmp[subY][subX];
            }
          }
        }
      }

      winogradKernel = TensorMap<const Tensor<const SCALAR, 3>>(
        transWeights.data(), outChannels, inChannels, inTileXSize * inTileYSize);
    }

    else {
      numTilesX = 0; //not used in this branch
      numTilesY = 0; //not used in this branch
      inTileXYSize = 0; //not used in this branch
      outTileXYSize = 0; //not used in this branch

      TENSOR4 kernel = TensorMap<const Tensor<const SCALAR, 4>>(desc.weights.data(), convXSize, convYSize, inChannels, outChannels);
      imagePatchSize = convXSize * convYSize * inChannels;
      Eigen::array<Eigen::Index, 4> dimensionPermutatation = {3, 2, 0, 1};
      Eigen::array<Eigen::Index, 2> newShape = {outChannels, imagePatchSize};
      imagePatchKernel = kernel.shuffle(dimensionPermutatation).reshape(newShape);
#ifdef ENCLOSURE_EIGEN_SIMD
      if(convXSize == 1 && convYSize == 1 && outChannels % (4 * ENCLOSURE_WINOGRAD_NV) == 0) {
        pointwiseWeights.resize((size_t)inChannels * outChannels);
        for(int oc = 0; oc < outChannels; oc++)
          for(int ic = 0; ic < inChannels; ic++)
            pointwiseWeights[(size_t)ic * outChannels + oc] = desc.weights[(size_t)oc * inChannels + ic];
      }
#endif
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      constexpr int inTileXSize = 6;
      constexpr int inTileYSize = 6;
      size_t totalChannelsRounded = roundUpToMultiple(inChannels,32) + roundUpToMultiple(outChannels,32);
      size_t sizeForTransforms = totalChannelsRounded * maxBatchSize * numTilesY * numTilesX * inTileXSize * inTileYSize;
      size_t sizeForTileBufs = 2 * inTileXSize * inTileYSize * roundUpToMultiple(std::max(inChannels,outChannels),32);
      return sizeForTransforms + sizeForTileBufs;
    }
    return 0;
  }

  void apply(ComputeHandleInternal* handle, CONSTTENSORMAP4* input, TENSORMAP4* output, float* convWorkspace, bool accumulate) const {
    (void)handle;
    assert(output->dimension(0) == outChannels);
    assert(input->dimension(0) == inChannels);
    assert(input->dimension(1) == nnXLen);
    assert(input->dimension(2) == nnYLen);
    const int batchSize = input->dimension(3);

#ifdef ENCLOSURE_EIGEN_SIMD
    if(!directWeights.empty()) {
      const size_t inPerBatch = (size_t)nnXLen * nnYLen * inChannels;
      const size_t outPerBatch = (size_t)nnXLen * nnYLen * outChannels;
      for(int n = 0; n < batchSize; n++)
        directConvSparse<8>(input->data() + n * inPerBatch, output->data() + n * outPerBatch, directWeights.data(),
                            inChannels, outChannels, nnXLen, nnYLen, 3, accumulate,
                            nzIdx.data(), nzVal.data(), nzN.data());
      return;
    }
#endif
    if((convXSize == 3 && convYSize == 3) || (convXSize == 5 && convYSize == 5)) {
      constexpr int inTileXSize = 6;
      constexpr int inTileYSize = 6;
      const int inTileXOffset = convXSize == 5 ? -2 : -1;
      const int inTileYOffset = convYSize == 5 ? -2 : -1;
      const int outTileXSize = convXSize == 5 ? 2 : 4;
      const int outTileYSize = convYSize == 5 ? 2 : 4;

      float* tile = convWorkspace;
      float* tile2 = tile + inTileXSize * inTileYSize * roundUpToMultiple(std::max(inChannels,outChannels),32);
      float* convWorkspaceIn = tile2 + inTileXSize * inTileYSize * roundUpToMultiple(std::max(inChannels,outChannels),32);
      float* convWorkspaceOut = convWorkspaceIn + roundUpToMultiple(inChannels,32) * batchSize * numTilesY * numTilesX * inTileXSize * inTileYSize;
      TENSORMAP3 transformedInput(convWorkspaceIn, inChannels, batchSize * numTilesY * numTilesX, inTileXSize * inTileYSize);
      TENSORMAP3 transformedOutput(convWorkspaceOut, outChannels, batchSize * numTilesY * numTilesX, inTileXSize * inTileYSize);
      for(int n = 0; n < batchSize; n++) {
        for(int yTile = 0; yTile < numTilesY; yTile++) {
          for(int xTile = 0; xTile < numTilesX; xTile++) {
            for(int dy = 0; dy < inTileYSize; dy++) {
              for(int dx = 0; dx < inTileXSize; dx++) {
                int x = xTile*outTileXSize+dx+inTileXOffset;
                int y = yTile*outTileYSize+dy+inTileYOffset;
                int subTileIdx = dy * inTileXSize + dx;
                if(x < 0 || y < 0 || x >= nnXLen || y >= nnYLen) {
                  std::fill(tile + subTileIdx * inChannels, tile + (subTileIdx+1) * inChannels, 0.0f);
                }
                else {
                  //Enclosure fork: the point's channels are contiguous, (*input)(ic,x,y,n) for every ic.
                  std::memcpy(tile + subTileIdx * inChannels, &(*input)(0,x,y,n), sizeof(float) * inChannels);
                }
              }
            }

            for(int subY = 0; subY < inTileYSize; subY++) {
              float* __restrict t0 = &tile[(subY*inTileXSize+0)*inChannels];
              float* __restrict t1 = &tile[(subY*inTileXSize+1)*inChannels];
              float* __restrict t2 = &tile[(subY*inTileXSize+2)*inChannels];
              float* __restrict t3 = &tile[(subY*inTileXSize+3)*inChannels];
              float* __restrict t4 = &tile[(subY*inTileXSize+4)*inChannels];
              float* __restrict t5 = &tile[(subY*inTileXSize+5)*inChannels];
              for(int ic = 0; ic < inChannels; ic++) {
                float z0 = t0[ic];
                float z1 = t1[ic];
                float z2 = t2[ic];
                float z3 = t3[ic];
                float z4 = t4[ic];
                float z5 = t5[ic];
                t0[ic] = 4.0f*z0 - 5.0f*z2 + z4;
                t1[ic] = - 4.0f*z1 - 4.0f*z2 + z3 + z4;
                t2[ic] =   4.0f*z1 - 4.0f*z2 - z3 + z4;
                t3[ic] = - 2.0f*z1 - z2 + 2.0f*z3 + z4;
                t4[ic] =   2.0f*z1 - z2 - 2.0f*z3 + z4;
                t5[ic] = 4.0f*z1 - 5.0f*z3 + z5;
              }
            }
            for(int subX = 0; subX < inTileXSize; subX++) {
              float* __restrict t0 = &tile[(0*inTileXSize+subX)*inChannels];
              float* __restrict t1 = &tile[(1*inTileXSize+subX)*inChannels];
              float* __restrict t2 = &tile[(2*inTileXSize+subX)*inChannels];
              float* __restrict t3 = &tile[(3*inTileXSize+subX)*inChannels];
              float* __restrict t4 = &tile[(4*inTileXSize+subX)*inChannels];
              float* __restrict t5 = &tile[(5*inTileXSize+subX)*inChannels];
              for(int ic = 0; ic < inChannels; ic++) {
                float z0 = t0[ic];
                float z1 = t1[ic];
                float z2 = t2[ic];
                float z3 = t3[ic];
                float z4 = t4[ic];
                float z5 = t5[ic];
                t0[ic] = 4.0f*z0 - 5.0f*z2 + z4;
                t1[ic] = - 4.0f*z1 - 4.0f*z2 + z3 + z4;
                t2[ic] =   4.0f*z1 - 4.0f*z2 - z3 + z4;
                t3[ic] = - 2.0f*z1 - z2 + 2.0f*z3 + z4;
                t4[ic] =   2.0f*z1 - z2 - 2.0f*z3 + z4;
                t5[ic] = 4.0f*z1 - 5.0f*z3 + z5;
              }
            }
            int batchTileXTileY = n * numTilesY * numTilesX + yTile * numTilesX + xTile;
            for(int dy = 0; dy < inTileYSize; dy++) {
              for(int dx = 0; dx < inTileXSize; dx++) {
                int subTileIdx = dy * inTileXSize + dx;
                std::memcpy(&transformedInput(0, batchTileXTileY, subTileIdx), &tile[subTileIdx*inChannels],
                            sizeof(float) * inChannels);
              }
            }
          }
        }
      }

#ifdef ENCLOSURE_EIGEN_SIMD
      //winogradKernel is (oc, ic, subTile) and the transformed tensors (c, tile, subTile), all column major: each
      //sub-tile's weights are [ic][oc] and its tiles [tile][c], the layouts winogradSubTileProduct reads and writes.
      if(outChannels % (4 * ENCLOSURE_WINOGRAD_NV) == 0) {
        const int nT = batchSize * numTilesY * numTilesX;
        for(int subTileIdx = 0; subTileIdx < inTileYSize * inTileXSize; subTileIdx++)
          winogradSubTileProduct(
            winogradKernel.data() + (size_t)subTileIdx * outChannels * inChannels,
            transformedInput.data() + (size_t)subTileIdx * nT * inChannels,
            transformedOutput.data() + (size_t)subTileIdx * nT * outChannels,
            inChannels, outChannels, nT);
      }
      else
#endif
      //TODO someday: Does eigen have a fast batched matrix multiply?
      //Here we just manually iterate over the 36 matrices that need to get multiplied.
      //Also, if eigen were to support *interleaved* matrices (viewing it as a matrix whose element is
      //a vector of length 36 instead of a float), that might allow for improved transform/untransform implementations.
      for(int dy = 0; dy < inTileYSize; dy++) {
        for(int dx = 0; dx < inTileXSize; dx++) {
          int subTileIdx = dy * inTileXSize + dx;
          auto transformedInputMap = Eigen::Map<Eigen::Matrix<SCALAR,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>>(
            (float*)transformedInput.data() + subTileIdx * batchSize * numTilesY * numTilesX * inChannels,
            inChannels,
            batchSize * numTilesY * numTilesX
          );
          auto winogradKernelMap = Eigen::Map<Eigen::Matrix<SCALAR,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>>(
            (float*)winogradKernel.data() + subTileIdx * outChannels * inChannels,
            outChannels,
            inChannels
          );
          auto transformedOutputMap = Eigen::Map<Eigen::Matrix<SCALAR,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>>(
            (float*)transformedOutput.data() + subTileIdx * batchSize * numTilesY * numTilesX * outChannels,
            outChannels,
            batchSize * numTilesY * numTilesX
          );
          transformedOutputMap = winogradKernelMap * transformedInputMap;
        }
      }

      for(int n = 0; n < batchSize; n++) {
        for(int yTile = 0; yTile < numTilesY; yTile++) {
          for(int xTile = 0; xTile < numTilesX; xTile++) {
            int batchTileXTileY = n * numTilesY * numTilesX + yTile * numTilesX + xTile;
            for(int dy = 0; dy < inTileYSize; dy++) {
              for(int dx = 0; dx < inTileXSize; dx++) {
                int subTileIdx = dy * inTileXSize + dx;
                std::memcpy(&tile[subTileIdx*outChannels], &transformedOutput(0, batchTileXTileY, subTileIdx),
                            sizeof(float) * outChannels);
              }
            }

            if(convXSize == 5 && convYSize == 5) {
              for(int subY = 0; subY < inTileYSize; subY++) {
                float* __restrict t0 = &tile[(subY*inTileXSize+0)*outChannels];
                float* __restrict t1 = &tile[(subY*inTileXSize+1)*outChannels];
                float* __restrict t2 = &tile[(subY*inTileXSize+2)*outChannels];
                float* __restrict t3 = &tile[(subY*inTileXSize+3)*outChannels];
                float* __restrict t4 = &tile[(subY*inTileXSize+4)*outChannels];
                float* __restrict t5 = &tile[(subY*inTileXSize+5)*outChannels];
                for(int oc = 0; oc < outChannels; oc++) {
                  float z0 = t0[oc];
                  float z1 = t1[oc];
                  float z2 = t2[oc];
                  float z3 = t3[oc];
                  float z4 = t4[oc];
                  float z5 = t5[oc];
                  t0[oc] = z0 + z1 + z2 + z3 + z4;
                  t1[oc] = (z1-z2) + 2.0f*(z3-z4) + z5;
                }
              }
              for(int subX = 0; subX < outTileXSize; subX++) {
                float* __restrict t0 = &tile[(0*inTileXSize+subX)*outChannels];
                float* __restrict t1 = &tile[(1*inTileXSize+subX)*outChannels];
                float* __restrict t2 = &tile[(2*inTileXSize+subX)*outChannels];
                float* __restrict t3 = &tile[(3*inTileXSize+subX)*outChannels];
                float* __restrict t4 = &tile[(4*inTileXSize+subX)*outChannels];
                float* __restrict t5 = &tile[(5*inTileXSize+subX)*outChannels];
                for(int oc = 0; oc < outChannels; oc++) {
                  float z0 = t0[oc];
                  float z1 = t1[oc];
                  float z2 = t2[oc];
                  float z3 = t3[oc];
                  float z4 = t4[oc];
                  float z5 = t5[oc];
                  t0[oc] = z0 + z1 + z2 + z3 + z4;
                  t1[oc] = (z1-z2) + 2.0f*(z3-z4) + z5;
                }
              }
            }
            else {
              for(int subY = 0; subY < inTileYSize; subY++) {
                float* __restrict t0 = &tile[(subY*inTileXSize+0)*outChannels];
                float* __restrict t1 = &tile[(subY*inTileXSize+1)*outChannels];
                float* __restrict t2 = &tile[(subY*inTileXSize+2)*outChannels];
                float* __restrict t3 = &tile[(subY*inTileXSize+3)*outChannels];
                float* __restrict t4 = &tile[(subY*inTileXSize+4)*outChannels];
                float* __restrict t5 = &tile[(subY*inTileXSize+5)*outChannels];
                for(int oc = 0; oc < outChannels; oc++) {
                  float z0 = t0[oc];
                  float z1 = t1[oc];
                  float z2 = t2[oc];
                  float z3 = t3[oc];
                  float z4 = t4[oc];
                  float z5 = t5[oc];
                  t0[oc] = z0 + z1 + z2 + z3 + z4;
                  t1[oc] = (z1-z2) + 2.0f*(z3-z4);
                  t2[oc] = (z1+z2) + 4.0f*(z3+z4);
                  t3[oc] = (z1-z2) + 8.0f*(z3-z4) + z5;
                }
              }
              for(int subX = 0; subX < outTileXSize; subX++) {
                float* __restrict t0 = &tile[(0*inTileXSize+subX)*outChannels];
                float* __restrict t1 = &tile[(1*inTileXSize+subX)*outChannels];
                float* __restrict t2 = &tile[(2*inTileXSize+subX)*outChannels];
                float* __restrict t3 = &tile[(3*inTileXSize+subX)*outChannels];
                float* __restrict t4 = &tile[(4*inTileXSize+subX)*outChannels];
                float* __restrict t5 = &tile[(5*inTileXSize+subX)*outChannels];
                for(int oc = 0; oc < outChannels; oc++) {
                  float z0 = t0[oc];
                  float z1 = t1[oc];
                  float z2 = t2[oc];
                  float z3 = t3[oc];
                  float z4 = t4[oc];
                  float z5 = t5[oc];
                  t0[oc] = z0 + z1 + z2 + z3 + z4;
                  t1[oc] = (z1-z2) + 2.0f*(z3-z4);
                  t2[oc] = (z1+z2) + 4.0f*(z3+z4);
                  t3[oc] = (z1-z2) + 8.0f*(z3-z4) + z5;
                }
              }
            }

            if(accumulate) {
              for(int dy = 0; dy < outTileYSize; dy++) {
                for(int dx = 0; dx < outTileXSize; dx++) {
                  int x = xTile*outTileXSize+dx;
                  int y = yTile*outTileYSize+dy;
                  if(!(x < 0 || y < 0 || x >= nnXLen || y >= nnYLen)) {
                    int subTileIdx = dy * inTileXSize + dx;
                    float* __restrict dst = &(*output)(0,x,y,n);
                    const float* __restrict src = &tile[subTileIdx*outChannels];
                    for(int oc = 0; oc < outChannels; oc++) {
                      dst[oc] += src[oc];
                    }
                  }
                }
              }
            }
            else {
              for(int dy = 0; dy < outTileYSize; dy++) {
                for(int dx = 0; dx < outTileXSize; dx++) {
                  int x = xTile*outTileXSize+dx;
                  int y = yTile*outTileYSize+dy;
                  if(!(x < 0 || y < 0 || x >= nnXLen || y >= nnYLen)) {
                    int subTileIdx = dy * inTileXSize + dx;
                    std::memcpy(&(*output)(0,x,y,n), &tile[subTileIdx*outChannels], sizeof(float) * outChannels);
                  }
                }
              }
            }
          }
        }
      }
    }
#ifdef ENCLOSURE_EIGEN_SIMD
    else if(!pointwiseWeights.empty() && !accumulate) {
      //The points are the tiles of one product: input [point][ic], output [point][oc].
      winogradSubTileProduct(pointwiseWeights.data(), input->data(), output->data(), inChannels, outChannels,
                             nnXLen * nnYLen * batchSize);
    }
#endif
    else {
      Eigen::array<Eigen::Index, 2> imagePatchColVectorShape = {imagePatchSize, nnXLen*nnYLen*batchSize};
      Eigen::array<Eigen::IndexPair<int>, 1> contractionDims = {Eigen::IndexPair<int>(1, 0)};
      Eigen::array<Eigen::Index, 4> outputShape = {outChannels,nnXLen,nnYLen,batchSize};
      auto imagePatches = input->extract_image_patches(convXSize,convYSize).reshape(imagePatchColVectorShape);
      auto convolution = imagePatchKernel.contract(imagePatches, contractionDims).reshape(outputShape);
      if(accumulate)
        *output += convolution;
      else
        *output = convolution;
    }
  }
};

//--------------------------------------------------------------

struct BatchNormLayer {
  const string name;
  const int activation;

  vector<float> mergedScale;
  vector<float> mergedBias;

  BatchNormLayer() = delete;
  BatchNormLayer(const BatchNormLayer&) = delete;
  BatchNormLayer& operator=(const BatchNormLayer&) = delete;

  BatchNormLayer(
    const BatchNormLayerDesc& desc,
    const ActivationLayerDesc& actDesc
  ) :
    name(desc.name),
    activation(actDesc.activation)
  {
    int numChannels = desc.numChannels;

    testAssert(desc.mergedScale.size() == numChannels);
    testAssert(desc.mergedBias.size() == numChannels);

    mergedScale.resize(numChannels);
    mergedBias.resize(numChannels);
    for(int c = 0; c < numChannels; c++) {
      mergedScale[c] = desc.mergedScale[c];
      mergedBias[c] = desc.mergedBias[c];
    }
  }

  // Mask should be in 'NHW' format (no "C" channel).
  void apply(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask
  ) const {
#ifdef ENCLOSURE_EIGEN_SIMD
    //One pass over the points, the channels contiguous (the chips below walk one channel with a stride). The same
    //arithmetic per value; input and output may be the same tensor.
    if(activation == ACTIVATION_IDENTITY || activation == ACTIVATION_RELU) {
      const int numC = input->dimension(0);
      const int64_t numPoints = input->size() / numC;
      const float* in = input->data();
      float* out = output->data();
      const float* m = mask->data();
      const float* scale = mergedScale.data();
      const float* bias = mergedBias.data();
      const bool relu = activation == ACTIVATION_RELU;
      for(int64_t p = 0; p < numPoints; p++) {
        const float* x = in + p * numC;
        float* o = out + p * numC;
        if(m[p] != 1.0f)
          std::fill(o, o + numC, 0.0f);
        else if(relu)
          for(int c = 0; c < numC; c++) {
            const float v = x[c] * scale[c] + bias[c];
            o[c] = v < 0.0f ? 0.0f : v;  //std::max(v, 0.0f), as cwiseMax
          }
        else
          for(int c = 0; c < numC; c++)
            o[c] = x[c] * scale[c] + bias[c];
      }
      return;
    }
#endif
    for(int c = 0; c < input->dimension(0); c++) {
      auto inC = input->chip(c, 0);
      auto x = inC * mergedScale[c] + mergedBias[c];
      auto z = TENSOR3(mask->dimension(0), mask->dimension(1), mask->dimension(2)).setZero();

    if(activation == ACTIVATION_IDENTITY)
      output->chip(c, 0) = (*mask == 1.0f).select(x, z);
    else if(activation == ACTIVATION_RELU)
      output->chip(c, 0) = (*mask == 1.0f).select(x.cwiseMax(0.0f), z);
    else if(activation == ACTIVATION_MISH)
      output->chip(c, 0) = (*mask == 1.0f).select(x * (x.cwiseMin(20.0f).exp().log1p() + (x.cwiseMax(20.0f) - 20.0f)).tanh(), z);
    else if(activation == ACTIVATION_SILU)
      output->chip(c, 0) = (*mask == 1.0f).select(x / ((-x).exp() + 1.0f), z);
    else if(activation == ACTIVATION_MISH_SCALE8)
      testAssert(false); // Eigen does not use scaled mish activations due to no fp16
    else
      testAssert(false);
    }
  }
};

//--------------------------------------------------------------

struct ActivationLayer {
  const string name;
  const int activation;

  ActivationLayer() = delete;
  ActivationLayer(const ActivationLayer&) = delete;
  ActivationLayer& operator=(const ActivationLayer&) = delete;

  ActivationLayer(const ActivationLayerDesc& desc)
    : name(desc.name),
      activation(desc.activation)
  {}

  template <int N>
  void apply(const Tensor<SCALAR, N>* input, Tensor<SCALAR, N>* output) const {
    if(activation == ACTIVATION_IDENTITY)
      *output = *input;
    else if(activation == ACTIVATION_RELU)
      *output = input->cwiseMax(0.0f);
    else if(activation == ACTIVATION_MISH)
      *output = (*input) * ((input->cwiseMin(20.0f)).exp().log1p() + (input->cwiseMax(20.0f) - 20.0f)).tanh();
    else if(activation == ACTIVATION_SILU)
      *output = (*input) / ((-*input).exp() + 1.0f);
    else if(activation == ACTIVATION_MISH_SCALE8)
      testAssert(false); // Eigen does not use scaled mish activations due to no fp16
    else
      testAssert(false);
  }
  template <int N>
  void apply(const TensorMap<Tensor<SCALAR, N>>* input, TensorMap<Tensor<SCALAR, N>>* output) const {
    if(activation == ACTIVATION_IDENTITY)
      *output = *input;
    else if(activation == ACTIVATION_RELU)
      *output = input->cwiseMax(0.0f);
    else if(activation == ACTIVATION_MISH)
      *output = (*input) * ((input->cwiseMin(20.0f)).exp().log1p() + (input->cwiseMax(20.0f) - 20.0f)).tanh();
    else if(activation == ACTIVATION_SILU)
      *output = (*input) / ((-*input).exp() + 1.0f);
    else if(activation == ACTIVATION_MISH_SCALE8)
      testAssert(false); // Eigen does not use scaled mish activations due to no fp16
    else
      testAssert(false);
  }
};

//--------------------------------------------------------------

struct MatMulLayer {
  const string name;
  const int inChannels;
  const int outChannels;

  TENSOR2 weights;

  MatMulLayer() = delete;
  MatMulLayer(const MatMulLayer&) = delete;
  MatMulLayer& operator=(const MatMulLayer&) = delete;

  MatMulLayer(const MatMulLayerDesc& desc)
    : name(desc.name),
      inChannels(desc.inChannels),
      outChannels(desc.outChannels)
  {
    if(inChannels > 0 && outChannels > 0) {
      weights = TENSOR2(desc.outChannels, desc.inChannels);
      memcpy(weights.data(), desc.weights.data(), sizeof(SCALAR) * weights.size());
    }
  }

  void apply(CONSTTENSORMAP2* in, TENSORMAP2* out) const {
    Eigen::array<Eigen::IndexPair<int>, 1> product_dims = { Eigen::IndexPair<int>(1, 0) };
    *out = weights.contract(*in, product_dims);
  }
};

struct MatBiasLayer {
  const string name;
  const std::vector<float> weights;

  MatBiasLayer() = delete;
  MatBiasLayer(const MatBiasLayer&) = delete;
  MatBiasLayer& operator=(const MatBiasLayer&) = delete;

  MatBiasLayer(const MatBiasLayerDesc& desc)
    : name(desc.name),
      weights(desc.weights)
  {}

  void apply(TENSORMAP2* mat) const {
    for(int n = 0; n < mat->dimension(1); n++) {
      for(int c = 0; c < mat->dimension(0); c++) {
        (*mat)(c, n) += weights[c];
      }
    }
  }
};

// --------------------------------------------------------------------------------------------------------------

// Lightweight RMSNorm used inside transformer blocks (weight only, no bias)
struct TransformerRMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  vector<float> weight;

  TransformerRMSNormLayer() = delete;
  TransformerRMSNormLayer(const TransformerRMSNormLayer&) = delete;
  TransformerRMSNormLayer& operator=(const TransformerRMSNormLayer&) = delete;

  TransformerRMSNormLayer(const TransformerRMSNormDesc& desc)
    : name(desc.name),
      numChannels(desc.numChannels),
      epsilon(desc.epsilon),
      weight(desc.weight)
  {}

  // Apply RMSNorm: for each spatial position, normalize across channels, scale by weight, mask output.
  // Input/output are NHWC layout as (C,W,H,N).
  void apply(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask
  ) const {
    int batchSize = input->dimension(3);
    int nnYLen = input->dimension(2);
    int nnXLen = input->dimension(1);

    for(int n = 0; n < batchSize; n++) {
      for(int h = 0; h < nnYLen; h++) {
        for(int w = 0; w < nnXLen; w++) {
          float maskVal = (*mask)(w, h, n);
          if(maskVal == 0.0f) {
            for(int c = 0; c < numChannels; c++)
              (*output)(c, w, h, n) = 0.0f;
            continue;
          }
          // Compute sum of squares
          float sumSq = 0.0f;
          for(int c = 0; c < numChannels; c++) {
            float v = (*input)(c, w, h, n);
            sumSq += v * v;
          }
          float rms = 1.0f / sqrtf(sumSq / (float)numChannels + epsilon);
          for(int c = 0; c < numChannels; c++) {
            (*output)(c, w, h, n) = (*input)(c, w, h, n) * rms * weight[c];
          }
        }
      }
    }
  }
};

// --------------------------------------------------------------------------------------------------------------

// Full-featured RMSNorm for trunk tip, with gamma/beta, spatial mode, and optional activation.
struct RMSNormLayer {
  const string name;
  const int numChannels;
  const float epsilon;
  const bool spatial;
  const int activation;
  vector<float> gamma;
  vector<float> beta;

  RMSNormLayer() = delete;
  RMSNormLayer(const RMSNormLayer&) = delete;
  RMSNormLayer& operator=(const RMSNormLayer&) = delete;

  RMSNormLayer(const RMSNormLayerDesc& desc, int activation_)
    : name(desc.name),
      numChannels(desc.numChannels),
      epsilon(desc.epsilon),
      spatial(desc.spatial),
      activation(activation_),
      gamma(desc.gamma),
      beta(desc.beta)
  {
    // All activation kinds desc.cpp can produce for a trunk tip are implemented in apply();
    // reject anything else so a future kind fails loudly instead of silently acting as identity.
    if(activation != ACTIVATION_IDENTITY && activation != ACTIVATION_RELU &&
       activation != ACTIVATION_MISH && activation != ACTIVATION_SILU)
      throw StringError(name + ": RMSNorm layer unsupported activation: " + Global::intToString(activation));
  }

  inline float applyActivation(float v) const {
    if(activation == ACTIVATION_RELU)
      return std::max(v, 0.0f);
    if(activation == ACTIVATION_MISH)
      return v * tanhf(v < 20.0f ? log1pf(expf(v)) : v);
    if(activation == ACTIVATION_SILU)
      return v / (1.0f + expf(-v));
    return v;
  }

  void apply(
    CONSTTENSORMAP4* input,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask,
    const float* maskSum
  ) const {
    int batchSize = input->dimension(3);
    int nnYLen = input->dimension(2);
    int nnXLen = input->dimension(1);
    (void)maskSum;

    if(!spatial) {
      // Non-spatial: per-position RMSNorm across channels (same as TransformerRMSNormLayer but with gamma+beta+activation)
      for(int n = 0; n < batchSize; n++) {
        for(int h = 0; h < nnYLen; h++) {
          for(int w = 0; w < nnXLen; w++) {
            float maskVal = (*mask)(w, h, n);
            if(maskVal == 0.0f) {
              for(int c = 0; c < numChannels; c++)
                (*output)(c, w, h, n) = 0.0f;
              continue;
            }
            float sumSq = 0.0f;
            for(int c = 0; c < numChannels; c++) {
              float v = (*input)(c, w, h, n);
              sumSq += v * v;
            }
            float rms = 1.0f / sqrtf(sumSq / (float)numChannels + epsilon);
            for(int c = 0; c < numChannels; c++) {
              float v = (*input)(c, w, h, n) * rms * gamma[c] + beta[c];
              (*output)(c, w, h, n) = applyActivation(v);
            }
          }
        }
      }
    }
    else {
      // Spatial: RMSNorm over all channels AND spatial positions for each batch element
      for(int n = 0; n < batchSize; n++) {
        float sumSq = 0.0f;
        int count = 0;
        for(int h = 0; h < nnYLen; h++) {
          for(int w = 0; w < nnXLen; w++) {
            float maskVal = (*mask)(w, h, n);
            if(maskVal == 0.0f)
              continue;
            for(int c = 0; c < numChannels; c++) {
              float v = (*input)(c, w, h, n);
              sumSq += v * v;
            }
            count++;
          }
        }
        float totalElts = (float)count * (float)numChannels;
        float rms = 1.0f / sqrtf(sumSq / totalElts + epsilon);
        for(int h = 0; h < nnYLen; h++) {
          for(int w = 0; w < nnXLen; w++) {
            float maskVal = (*mask)(w, h, n);
            if(maskVal == 0.0f) {
              for(int c = 0; c < numChannels; c++)
                (*output)(c, w, h, n) = 0.0f;
              continue;
            }
            for(int c = 0; c < numChannels; c++) {
              float v = (*input)(c, w, h, n) * rms * gamma[c] + beta[c];
              (*output)(c, w, h, n) = applyActivation(v);
            }
          }
        }
      }
    }
  }
};

// --------------------------------------------------------------------------------------------------------------

struct NormActConv {
  const BatchNormLayer norm;
  const ConvLayer conv;
  const int inChannels;
  const int outChannels;

  NormActConv() = delete;
  NormActConv(const NormActConv&) = delete;
  NormActConv& operator=(const NormActConv&) = delete;

  ~NormActConv(){}

  NormActConv(
    const BatchNormLayerDesc& normDesc,
    const ActivationLayerDesc& actDesc,
    const ConvLayerDesc& convDesc,
    int nnX,
    int nnY
  )
    : norm(normDesc,actDesc),
      conv(convDesc,nnX,nnY),
      inChannels(convDesc.inChannels),
      outChannels(convDesc.outChannels)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    return conv.requiredConvWorkspaceElts(maxBatchSize);
  }

  void apply(
    ComputeHandleInternal* handle,
    TENSORMAP4* input,
    TENSORMAP4* inputScratch,
    TENSORMAP4* output,
    CONSTTENSORMAP3* mask,
    float* convWorkspace,
    bool accumulate
  ) const {
    norm.apply(input, inputScratch, mask);
    conv.apply(handle, inputScratch, output, convWorkspace, accumulate);
  }
};



// --------------------------------------------------------------------------------------------------------------

struct ResidualBlockIntf {
  virtual ~ResidualBlockIntf(){}

  virtual void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const = 0;

  virtual size_t requiredConvWorkspaceElts(size_t maxBatchSize) const = 0;
};

// --------------------------------------------------------------------------------------------------------------

struct ResidualBlock final : public ResidualBlockIntf {
  const string name;
  const NormActConv normActConv1;
  const NormActConv normActConv2;

  ResidualBlock() = delete;
  ResidualBlock(const ResidualBlock&) = delete;
  ResidualBlock& operator=(const ResidualBlock&) = delete;

  ~ResidualBlock(){}

  ResidualBlock(const ResidualBlockDesc& desc, int nnX, int nnY)
    : name(desc.name),
      normActConv1(desc.preBN,desc.preActivation,desc.regularConv,nnX,nnY),
      normActConv2(desc.midBN,desc.midActivation,desc.finalConv,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    return std::max(
      normActConv1.requiredConvWorkspaceElts(maxBatchSize),
      normActConv2.requiredConvWorkspaceElts(maxBatchSize)
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> midInBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<float*> midScratchBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    TENSORMAP4 midIn(midInBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 midScratch(midScratchBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);

    normActConv1.apply(handle, trunk, trunkScratch, &midIn, mask, convWorkspace, false);
    normActConv2.apply(handle, &midIn, &midScratch, trunk, mask, convWorkspace, true);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct GlobalPoolingResidualBlock final : public ResidualBlockIntf {
  const string name;
  const BatchNormLayer preBN;
  const ConvLayer regularConv;
  const ConvLayer gpoolConv;
  const BatchNormLayer gpoolBN;
  const MatMulLayer gpoolToBiasMul;
  const NormActConv normActConv2;

  GlobalPoolingResidualBlock() = delete;
  GlobalPoolingResidualBlock(const GlobalPoolingResidualBlock&) = delete;
  GlobalPoolingResidualBlock& operator=(const GlobalPoolingResidualBlock&) = delete;

  ~GlobalPoolingResidualBlock(){}

  GlobalPoolingResidualBlock(const GlobalPoolingResidualBlockDesc& desc, int nnX, int nnY)
    : name(desc.name),
      preBN(desc.preBN,desc.preActivation),
      regularConv(desc.regularConv,nnX,nnY),
      gpoolConv(desc.gpoolConv,nnX,nnY),
      gpoolBN(desc.gpoolBN,desc.gpoolActivation),
      gpoolToBiasMul(desc.gpoolToBiasMul),
      normActConv2(desc.midBN,desc.midActivation,desc.finalConv,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,regularConv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,gpoolConv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,normActConv2.requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> regularOutBuf(scratch->allocator, scratch->getBufSizeXY(regularConv.outChannels));
    SizedBuf<float*> regularScratchBuf(scratch->allocator, scratch->getBufSizeXY(regularConv.outChannels));
    SizedBuf<float*> gpoolOutBuf(scratch->allocator, scratch->getBufSizeXY(gpoolConv.outChannels));
    SizedBuf<float*> gpoolOut2Buf(scratch->allocator, scratch->getBufSizeXY(gpoolConv.outChannels));
    SizedBuf<float*> gpoolConcatBuf(scratch->allocator, scratch->getBufSize(gpoolConv.outChannels*3));
    SizedBuf<float*> gpoolBiasBuf(scratch->allocator, scratch->getBufSize(regularConv.outChannels));

    TENSORMAP4 regularOut(regularOutBuf.buf, regularConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 regularScratch(regularScratchBuf.buf, regularConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 gpoolOut(gpoolOutBuf.buf, gpoolConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 gpoolOut2(gpoolOut2Buf.buf, gpoolConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 gpoolConcat(gpoolConcatBuf.buf, gpoolConv.outChannels*3, batchSize);
    TENSORMAP2 gpoolBias(gpoolBiasBuf.buf, regularConv.outChannels, batchSize);

    DTENSOR("trunk", trunk);
    DTENSOR("mask", mask);
    preBN.apply(trunk, trunkScratch, mask);
    DTENSOR("trunkScratch", trunkScratch);
    regularConv.apply(handle, trunkScratch, &regularOut, convWorkspace, false);
    DTENSOR("regularOut", &regularOut);
    gpoolConv.apply(handle, trunkScratch, &gpoolOut, convWorkspace, false);
    DTENSOR("gpoolOut", &gpoolOut);
    gpoolBN.apply(&gpoolOut, &gpoolOut2, mask);
    DTENSOR("gpoolOut2", &gpoolOut2);
    poolRowsGPool(&gpoolOut2, &gpoolConcat, mask, maskSum);
    gpoolToBiasMul.apply(&gpoolConcat, &gpoolBias);
    addNCBiasInplace(&regularOut, &gpoolBias);
    normActConv2.apply(handle, &regularOut, &regularScratch, trunk, mask, convWorkspace, true);
    DSHAPE("trunk", trunk);
    DSHAPE("trunkScratch", trunkScratch);
    DSHAPE("regularOut", &regularOut);
    DSHAPE("gpoolOut", &gpoolOut);
    DSHAPE("gpoolOut2", &gpoolOut2);
    DSHAPE("gpoolConcat", &gpoolConcat);
    DSHAPE("gpoolBias", &gpoolBias);
    DSHAPE("mask", mask);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct BlockStack {
  const int numBlocks;
  vector<pair<int, std::unique_ptr<ResidualBlockIntf>>> blocks;

  BlockStack() = delete;
  BlockStack(const BlockStack&) = delete;
  BlockStack& operator=(const BlockStack&) = delete;

  BlockStack(
    const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
    int nBlocks,
    int nnX,
    int nnY
  );

  ~BlockStack();

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const;

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const;
};

// --------------------------------------------------------------------------------------------------------------

struct NestedBottleneckResidualBlock final : public ResidualBlockIntf {
  const string name;
  const NormActConv normActConv1;
  const BlockStack blocks;
  const NormActConv normActConv2;

  NestedBottleneckResidualBlock() = delete;
  NestedBottleneckResidualBlock(const NestedBottleneckResidualBlock&) = delete;
  NestedBottleneckResidualBlock& operator=(const NestedBottleneckResidualBlock&) = delete;

  ~NestedBottleneckResidualBlock(){}

  NestedBottleneckResidualBlock(const NestedBottleneckResidualBlockDesc& desc, int nnX, int nnY)
    : name(desc.name),
      normActConv1(desc.preBN,desc.preActivation,desc.preConv,nnX,nnY),
      blocks(desc.blocks,desc.numBlocks,nnX,nnY),
      normActConv2(desc.postBN,desc.postActivation,desc.postConv,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    return std::max(
      normActConv1.requiredConvWorkspaceElts(maxBatchSize),
      std::max(
        blocks.requiredConvWorkspaceElts(maxBatchSize),
        normActConv2.requiredConvWorkspaceElts(maxBatchSize)
      )
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> midInBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    SizedBuf<float*> midScratchBuf(scratch->allocator, scratch->getBufSizeXY(normActConv1.outChannels));
    TENSORMAP4 midIn(midInBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 midScratch(midScratchBuf.buf, normActConv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);

    normActConv1.apply(handle, trunk, trunkScratch, &midIn, mask, convWorkspace, false);
    blocks.apply(handle,scratch,&midIn,&midScratch,mask,maskSum,convWorkspace);
    normActConv2.apply(handle, &midIn, &midScratch, trunk, mask, convWorkspace, true);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct TransformerAttentionBlock final : public ResidualBlockIntf {
  const string name;
  const int numHeads;
  const int numKVHeads;
  const int qHeadDim;
  const int vHeadDim;
  const bool useRope;
  const bool learnableRope;
  const int inChannels;

  const TransformerRMSNormLayer preLN;
  const MatMulLayer qProj;
  const MatMulLayer kProj;
  const MatMulLayer vProj;
  const MatMulLayer outProj;

  // Precomputed RoPE cos/sin tables
  vector<float> ropeCosTable;
  vector<float> ropeSinTable;
  int ropeNumPairs;

  TransformerAttentionBlock() = delete;
  TransformerAttentionBlock(const TransformerAttentionBlock&) = delete;
  TransformerAttentionBlock& operator=(const TransformerAttentionBlock&) = delete;

  ~TransformerAttentionBlock(){}

  TransformerAttentionBlock(const TransformerAttentionDesc& desc, int nnX, int nnY)
    : name(desc.name),
      numHeads(desc.numHeads),
      numKVHeads(desc.numKVHeads),
      qHeadDim(desc.qHeadDim),
      vHeadDim(desc.vHeadDim),
      useRope(desc.useRope),
      learnableRope(desc.learnableRope),
      inChannels(desc.qProj.inChannels),
      preLN(desc.preLN),
      qProj(desc.qProj),
      kProj(desc.kProj),
      vProj(desc.vProj),
      outProj(desc.outProj),
      ropeNumPairs(0)
  {
    if(useRope) {
      ropeNumPairs = qHeadDim / 2;
      int paddedNNXYLen = nnX * nnY;
      desc.computeRopeCosSin(nnX, nnY, paddedNNXYLen, ropeCosTable, ropeSinTable);
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    (void)maxBatchSize;
    return 0;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    (void)convWorkspace;
    int batchSize = trunk->dimension(3);
    int nnXLen = handle->nnXLen;
    int nnYLen = handle->nnYLen;
    int seqLen = nnXLen * nnYLen;

    int qTotalDim = numHeads * qHeadDim;
    int kTotalDim = numKVHeads * qHeadDim;
    int vTotalDim = numKVHeads * vHeadDim;

    // Step 1: RMSNorm: trunk -> trunkScratch
    preLN.apply(trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN Attn RMSNorm out", trunkScratch->data(), batchSize, seqLen, inChannels, mask->data());
#endif

    // Step 2: Q/K/V projections
    // trunkScratch is (C, W, H, N) in NHWC Eigen layout.
    // We treat the spatial dims as sequence: reshape to (C, seqLen*N) for matmul.
    SizedBuf<float*> qBuf(scratch->allocator, scratch->getBufSizeXY(qTotalDim));
    SizedBuf<float*> kBuf(scratch->allocator, scratch->getBufSizeXY(kTotalDim));
    SizedBuf<float*> vBuf(scratch->allocator, scratch->getBufSizeXY(vTotalDim));

    {
      TENSORMAP2 trunkFlat(trunkScratch->data(), inChannels, seqLen * batchSize);
      TENSORMAP2 qFlat(qBuf.buf, qTotalDim, seqLen * batchSize);
      TENSORMAP2 kFlat(kBuf.buf, kTotalDim, seqLen * batchSize);
      TENSORMAP2 vFlat(vBuf.buf, vTotalDim, seqLen * batchSize);
      qProj.apply(&trunkFlat, &qFlat);
      kProj.apply(&trunkFlat, &kFlat);
      vProj.apply(&trunkFlat, &vFlat);
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint2D("EIGEN Attn Q", qBuf.buf, batchSize * seqLen, qTotalDim);
#endif

    // Step 3: Apply RoPE to Q and K
    if(useRope) {
      // Q is (qTotalDim, seqLen*N) = (numHeads*qHeadDim, seqLen*N)
      // View as: for each n,head: qHeadDim values at each seqLen position
      // Apply rotation to pairs of adjacent values
      auto applyRoPE = [&](float* data, int numBufHeads) {
        for(int n = 0; n < batchSize; n++) {
          for(int h = 0; h < numBufHeads; h++) {
            for(int xy = 0; xy < seqLen; xy++) {
              for(int p = 0; p < ropeNumPairs; p++) {
                // data layout is (totalDim, seqLen*N), column-major
                // For head h, pair p: channels are h*qHeadDim + 2*p and h*qHeadDim + 2*p + 1
                int c0 = h * qHeadDim + 2 * p;
                int c1 = c0 + 1;
                int col = n * seqLen + xy;
                int idx0 = c0 + col * (numBufHeads * qHeadDim);
                int idx1 = c1 + col * (numBufHeads * qHeadDim);

                // Look up cos/sin - indexing depends on learnable vs fixed
                int tableIdx;
                if(learnableRope) {
                  // Learnable: per KV head. For Q heads, map to corresponding KV head.
                  int kvh = h * numKVHeads / numBufHeads;
                  tableIdx = (kvh * ropeNumPairs + p) * seqLen + xy;
                } else {
                  tableIdx = p * seqLen + xy;
                }
                float cosVal = ropeCosTable[tableIdx];
                float sinVal = ropeSinTable[tableIdx];

                float x0 = data[idx0];
                float x1 = data[idx1];
                data[idx0] = x0 * cosVal - x1 * sinVal;
                data[idx1] = x0 * sinVal + x1 * cosVal;
              }
            }
          }
        }
      };

      applyRoPE(qBuf.buf, numHeads);
      applyRoPE(kBuf.buf, numKVHeads);
    }

    // Step 4: Scaled dot-product attention (two-pass softmax)
    // Q: (numHeads*qHeadDim, seqLen*N), K: (numKVHeads*qHeadDim, seqLen*N), V: (numKVHeads*vHeadDim, seqLen*N)
    // Output: (numHeads*vHeadDim, seqLen*N)
    SizedBuf<float*> attnOutBuf(scratch->allocator, scratch->getBufSizeXY(numHeads * vHeadDim));

    {
      float scale = 1.0f / sqrtf((float)qHeadDim);
      int kvGroupSize = numHeads / numKVHeads;

      // Precompute flat mask for this batch: maskFlat[n*seqLen + xy]
      vector<float> maskFlat(batchSize * seqLen);
      for(int n = 0; n < batchSize; n++)
        for(int xy = 0; xy < seqLen; xy++)
          maskFlat[n * seqLen + xy] = (*mask)(xy % nnXLen, xy / nnXLen, n);

      // For each batch and head, compute attention using Eigen matmul for Q*K^T and softmax*V
      // scores = Q^T * K (seqLen x seqLen) for one head of one batch element
      // We allocate a scores buffer once and reuse it
      vector<float> scoresBuf(seqLen * seqLen);

      for(int n = 0; n < batchSize; n++) {
        for(int h = 0; h < numHeads; h++) {
          int kvh = h / kvGroupSize;

          // Q_h for this (n,h): qHeadDim x seqLen, starting at column n*seqLen, rows h*qHeadDim
          // In memory: qBuf is (qTotalDim, seqLen*N) column-major
          // Q_h row d, col s => qBuf[(h*qHeadDim + d) + (n*seqLen + s) * qTotalDim]
          // K_kvh similarly from kBuf
          // Q and K for this (n, h): qHeadDim x seqLen, with stride qTotalDim between columns
          auto qStrided = Eigen::Map<Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>,
                                     Eigen::Unaligned, Eigen::Stride<Eigen::Dynamic,1>>(
            qBuf.buf + (size_t)n * seqLen * qTotalDim + h * qHeadDim,
            qHeadDim, seqLen,
            Eigen::Stride<Eigen::Dynamic,1>(qTotalDim, 1)
          );
          auto kStrided = Eigen::Map<Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>,
                                     Eigen::Unaligned, Eigen::Stride<Eigen::Dynamic,1>>(
            kBuf.buf + (size_t)n * seqLen * kTotalDim + kvh * qHeadDim,
            qHeadDim, seqLen,
            Eigen::Stride<Eigen::Dynamic,1>(kTotalDim, 1)
          );

          // scores = Q^T * K  (seqLen x seqLen), scores[qi][ki] = dot(Q[:,qi], K[:,ki])
          auto scoresMap = Eigen::Map<Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>>(
            scoresBuf.data(), seqLen, seqLen
          );
          scoresMap.noalias() = qStrided.transpose() * kStrided;
          scoresMap *= scale;

          // Apply mask and softmax row-wise (each row qi is a query)
          const float* maskN = maskFlat.data() + n * seqLen;
          for(int qi = 0; qi < seqLen; qi++) {
            if(maskN[qi] == 0.0f) {
              // Zero out this row's contribution
              for(int ki = 0; ki < seqLen; ki++)
                scoresBuf[qi + ki * seqLen] = 0.0f;
              continue;
            }

            // Find max (excluding masked keys)
            float maxVal = -1e30f;
            for(int ki = 0; ki < seqLen; ki++) {
              if(maskN[ki] != 0.0f)
                maxVal = std::max(maxVal, scoresBuf[qi + ki * seqLen]);
            }

            // Compute exp and sum
            float sumExp = 0.0f;
            for(int ki = 0; ki < seqLen; ki++) {
              if(maskN[ki] != 0.0f) {
                float e = expf(scoresBuf[qi + ki * seqLen] - maxVal);
                scoresBuf[qi + ki * seqLen] = e;
                sumExp += e;
              } else {
                scoresBuf[qi + ki * seqLen] = 0.0f;
              }
            }

            // Normalize
            float invSum = 1.0f / sumExp;
            for(int ki = 0; ki < seqLen; ki++)
              scoresBuf[qi + ki * seqLen] *= invSum;
          }

          // attnOut = V * scores^T = V * softmax_weights
          // V_kvh: vHeadDim x seqLen (strided in vBuf)
          // scores: seqLen x seqLen (row qi gives weights over ki)
          // We want: out[:,qi] = sum_ki scores[qi,ki] * V[:,ki] = V * scores[qi,:]^T
          // i.e. out = V * scores^T  (vHeadDim x seqLen)
          auto vStrided = Eigen::Map<Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>,
                                     Eigen::Unaligned, Eigen::Stride<Eigen::Dynamic,1>>(
            vBuf.buf + (size_t)n * seqLen * vTotalDim + kvh * vHeadDim,
            vHeadDim, seqLen,
            Eigen::Stride<Eigen::Dynamic,1>(vTotalDim, 1)
          );
          auto outStrided = Eigen::Map<Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>,
                                       Eigen::Unaligned, Eigen::Stride<Eigen::Dynamic,1>>(
            attnOutBuf.buf + (size_t)n * seqLen * (numHeads * vHeadDim) + h * vHeadDim,
            vHeadDim, seqLen,
            Eigen::Stride<Eigen::Dynamic,1>(numHeads * vHeadDim, 1)
          );
          outStrided.noalias() = vStrided * scoresMap.transpose();
        }
      }
    }

    // Step 5: Output projection
    {
      int outC = outProj.outChannels;
      TENSORMAP2 attnFlat(attnOutBuf.buf, numHeads * vHeadDim, seqLen * batchSize);
      TENSORMAP2 outFlat(trunkScratch->data(), outC, seqLen * batchSize);
      outProj.apply(&attnFlat, &outFlat);
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN Attn outProj", trunkScratch->data(), batchSize, seqLen, inChannels, mask->data());
#endif

    // Step 6: Residual addition + mask
    for(int n = 0; n < batchSize; n++) {
      for(int h = 0; h < nnYLen; h++) {
        for(int w = 0; w < nnXLen; w++) {
          float maskVal = (*mask)(w, h, n);
          for(int c = 0; c < inChannels; c++) {
            (*trunk)(c, w, h, n) += (*trunkScratch)(c, w, h, n) * maskVal;
          }
        }
      }
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN Attn residual", trunk->data(), batchSize, seqLen, inChannels, mask->data());
#endif
  }
};

// --------------------------------------------------------------------------------------------------------------

struct TransformerFFNBlock final : public ResidualBlockIntf {
  const string name;
  const int numChannels;
  const int ffnChannels;
  const bool useSwiGLU;

  const TransformerRMSNormLayer preLN;
  const MatMulLayer linear1;
  std::unique_ptr<MatMulLayer> linearGate;
  const MatMulLayer linear2;

  TransformerFFNBlock() = delete;
  TransformerFFNBlock(const TransformerFFNBlock&) = delete;
  TransformerFFNBlock& operator=(const TransformerFFNBlock&) = delete;

  ~TransformerFFNBlock(){}

  TransformerFFNBlock(const TransformerFFNDesc& desc)
    : name(desc.name),
      numChannels(desc.numChannels),
      ffnChannels(desc.ffnChannels),
      useSwiGLU(desc.useSwiGLU),
      preLN(desc.preLN),
      linear1(desc.linear1),
      linear2(desc.linear2)
  {
    if(useSwiGLU) {
      linearGate = std::make_unique<MatMulLayer>(desc.linearGate);
    }
    if(!useSwiGLU) {
      throw StringError("Non-SwiGLU transformer FFN is not yet supported in Eigen backend");
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    (void)maxBatchSize;
    return 0;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)maskSum;
    (void)convWorkspace;
    int batchSize = trunk->dimension(3);
    int nnXLen = handle->nnXLen;
    int nnYLen = handle->nnYLen;
    int seqLen = nnXLen * nnYLen;

    // Step 1: RMSNorm
    preLN.apply(trunk, trunkScratch, mask);

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN FFN RMSNorm out", trunkScratch->data(), batchSize, seqLen, numChannels, mask->data());
#endif

    // Step 2: linear1 projection
    SizedBuf<float*> ffnBuf(scratch->allocator, scratch->getBufSizeXY(ffnChannels));
    {
      TENSORMAP2 trunkFlat(trunkScratch->data(), numChannels, seqLen * batchSize);
      TENSORMAP2 ffnFlat(ffnBuf.buf, ffnChannels, seqLen * batchSize);
      linear1.apply(&trunkFlat, &ffnFlat);
    }

    // Step 3: SwiGLU
    {
      SizedBuf<float*> gateBuf(scratch->allocator, scratch->getBufSizeXY(ffnChannels));
      {
        TENSORMAP2 trunkFlat(trunkScratch->data(), numChannels, seqLen * batchSize);
        TENSORMAP2 gateFlat(gateBuf.buf, ffnChannels, seqLen * batchSize);
        linearGate->apply(&trunkFlat, &gateFlat);
      }

      // SwiGLU: output = SiLU(linear1_out) * gate
      int totalSize = ffnChannels * seqLen * batchSize;
      for(int i = 0; i < totalSize; i++) {
        float a = ffnBuf.buf[i];
        float silu_a = a / (1.0f + expf(-a));
        ffnBuf.buf[i] = silu_a * gateBuf.buf[i];
      }
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint2D("EIGEN FFN SwiGLU", ffnBuf.buf, batchSize * seqLen, ffnChannels);
#endif

    // Step 4: linear2 projection
    {
      TENSORMAP2 ffnFlat(ffnBuf.buf, ffnChannels, seqLen * batchSize);
      TENSORMAP2 outFlat(trunkScratch->data(), numChannels, seqLen * batchSize);
      linear2.apply(&ffnFlat, &outFlat);
    }

    // Step 5: Residual addition + mask
    for(int n = 0; n < batchSize; n++) {
      for(int h = 0; h < nnYLen; h++) {
        for(int w = 0; w < nnXLen; w++) {
          float maskVal = (*mask)(w, h, n);
          for(int c = 0; c < numChannels; c++) {
            (*trunk)(c, w, h, n) += (*trunkScratch)(c, w, h, n) * maskVal;
          }
        }
      }
    }

#ifdef DEBUG_INTERMEDIATE_VALUES
    eigenDebugPrint3D("EIGEN FFN residual", trunk->data(), batchSize, seqLen, numChannels, mask->data());
#endif
  }
};

// --------------------------------------------------------------------------------------------------------------

//KataGame fork (2026-11-03, the engine repository's abscls-ra93.3): hybrid3's patch block (desc.h,
//PatchTransformerBlockDesc; model_pytorch.PatchTransformerBlock). The trunk's patches become tokens, the transformer
//attention and FFN blocks above run on the tokens' grid with a mask of ones (the PyTorch block's attention has no
//mask), and the tokens go back to the trunk's points, added times the mask. The token blocks get a handle and
//scratch buffers of the tokens' grid, so their sequence and RoPE positions are the grid's.
struct PatchTransformerBlock final : public ResidualBlockIntf {
  const string name;
  const int patchSize;
  const int padBefore;
  const int gridLen;
  const int trunkChannels;
  const int tokenChannels;

  const MatMulLayer packMul;
  const BlockStack blocks;
  const TransformerRMSNormLayer postLN;
  const MatMulLayer unpackMul;

  PatchTransformerBlock() = delete;
  PatchTransformerBlock(const PatchTransformerBlock&) = delete;
  PatchTransformerBlock& operator=(const PatchTransformerBlock&) = delete;

  ~PatchTransformerBlock(){}

  PatchTransformerBlock(const PatchTransformerBlockDesc& desc, int nnX, int nnY)
    : name(desc.name),
      patchSize(desc.patchSize),
      padBefore(desc.padBefore),
      gridLen(desc.gridLen),
      trunkChannels(desc.trunkNumChannels),
      tokenChannels(desc.tokenNumChannels),
      packMul(desc.packMul),
      blocks(desc.blocks,desc.numBlocks,desc.gridLen,desc.gridLen),
      postLN(desc.postLN),
      unpackMul(desc.unpackMul)
  {
    if(nnX != desc.posLen || nnY != desc.posLen)
      throw StringError(name + Global::strprintf(
        ": the patch block is built for a board of %d x %d, not %d x %d", desc.posLen, desc.posLen, nnX, nnY));
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const override {
    return blocks.requiredConvWorkspaceElts(maxBatchSize);
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    TENSORMAP4* trunk,
    TENSORMAP4* trunkScratch,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const override {
    (void)trunkScratch;
    (void)maskSum;
    const int batchSize = trunk->dimension(3);
    const int nnXLen = handle->nnXLen;
    const int nnYLen = handle->nnYLen;
    const int P = patchSize;
    const int G = gridLen;
    const int CP = trunkChannels * P * P;
    const int numTokens = G * G * batchSize;

    ComputeHandleInternal tokenHandle(G, G);
    ScratchBuffers tokenScratch(*scratch, G, G);

    // Step 1: each patch of the trunk times the mask as one token's channels, 0 off the board.
    SizedBuf<float*> packedBuf(scratch->allocator, tokenScratch.getBufSizeXY(CP));
    float* packed = packedBuf.buf;
    for(int n = 0; n < batchSize; n++) {
      for(int gy = 0; gy < G; gy++) {
        for(int gx = 0; gx < G; gx++) {
          float* token = packed + ((size_t)(n * G + gy) * G + gx) * CP;
          for(int dy = 0; dy < P; dy++) {
            for(int dx = 0; dx < P; dx++) {
              const int y = gy * P + dy - padBefore;
              const int x = gx * P + dx - padBefore;
              float* point = token + dy * P + dx;
              if(x < 0 || x >= nnXLen || y < 0 || y >= nnYLen) {
                for(int c = 0; c < trunkChannels; c++)
                  point[c * P * P] = 0.0f;
                continue;
              }
              const float maskVal = (*mask)(x, y, n);
              for(int c = 0; c < trunkChannels; c++)
                point[c * P * P] = (*trunk)(c, x, y, n) * maskVal;
            }
          }
        }
      }
    }

    // Step 2: the tokens, in the token width.
    SizedBuf<float*> tokensBuf(scratch->allocator, tokenScratch.getBufSizeXY(tokenChannels));
    SizedBuf<float*> tokensScratchBuf(scratch->allocator, tokenScratch.getBufSizeXY(tokenChannels));
    {
      TENSORMAP2 packedFlat(packed, CP, numTokens);
      TENSORMAP2 tokensFlat(tokensBuf.buf, tokenChannels, numTokens);
      packMul.apply(&packedFlat, &tokensFlat);
    }

    // Step 3: the attention and FFN blocks on the tokens, every token on (a mask of ones).
    SizedBuf<float*> onesBuf(scratch->allocator, tokenScratch.getBufSizeXY(1));
    std::fill(onesBuf.buf, onesBuf.buf + numTokens, 1.0f);
    vector<float> onesSum(batchSize, (float)(G * G));
    TENSORMAP4 tokens(tokensBuf.buf, tokenChannels, G, G, batchSize);
    TENSORMAP4 tokensScratch(tokensScratchBuf.buf, tokenChannels, G, G, batchSize);
    CONSTTENSORMAP3 ones(onesBuf.buf, G, G, batchSize);
    blocks.apply(&tokenHandle, &tokenScratch, &tokens, &tokensScratch, &ones, onesSum.data(), convWorkspace);

    // Step 4: the RMSNorm, and the map back to each patch's points.
    postLN.apply(&tokens, &tokensScratch, &ones);
    {
      TENSORMAP2 normedFlat(tokensScratchBuf.buf, tokenChannels, numTokens);
      TENSORMAP2 packedFlat(packed, CP, numTokens);
      unpackMul.apply(&normedFlat, &packedFlat);
    }

    // Step 5: each point's channels from its patch, times the mask, added to the trunk.
    for(int n = 0; n < batchSize; n++) {
      for(int y = 0; y < nnYLen; y++) {
        const int gy = (y + padBefore) / P;
        const int dy = (y + padBefore) % P;
        for(int x = 0; x < nnXLen; x++) {
          const int gx = (x + padBefore) / P;
          const int dx = (x + padBefore) % P;
          const float maskVal = (*mask)(x, y, n);
          const float* src = packed + ((size_t)(n * G + gy) * G + gx) * CP + dy * P + dx;
          for(int c = 0; c < trunkChannels; c++)
            (*trunk)(c, x, y, n) += src[c * P * P] * maskVal;
        }
      }
    }
  }
};

// --------------------------------------------------------------------------------------------------------------

BlockStack::BlockStack(
  const std::vector<std::pair<int, unique_ptr_void>>& descBlocks,
  int nBlocks,
  int nnX,
  int nnY
) :
  numBlocks(nBlocks)
{
  for (int i = 0; i < numBlocks; ++i) {
    if (descBlocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* blockDesc = (ResidualBlockDesc*)descBlocks[i].second.get();
      std::unique_ptr<ResidualBlockIntf> block = std::make_unique<ResidualBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(ORDINARY_BLOCK_KIND, std::move(block));
    }
    else if (descBlocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* blockDesc = (GlobalPoolingResidualBlockDesc*)descBlocks[i].second.get();
      std::unique_ptr<GlobalPoolingResidualBlock> block = std::make_unique<GlobalPoolingResidualBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(GLOBAL_POOLING_BLOCK_KIND, std::move(block));
    }
    else if (descBlocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* blockDesc = (NestedBottleneckResidualBlockDesc*)descBlocks[i].second.get();
      std::unique_ptr<NestedBottleneckResidualBlock> block = std::make_unique<NestedBottleneckResidualBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(NESTED_BOTTLENECK_BLOCK_KIND, std::move(block));
    }
    else if(descBlocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionDesc* blockDesc = (TransformerAttentionDesc*)descBlocks[i].second.get();
      std::unique_ptr<TransformerAttentionBlock> block = std::make_unique<TransformerAttentionBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(TRANSFORMER_ATTENTION_BLOCK_KIND, std::move(block));
    }
    else if(descBlocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNDesc* blockDesc = (TransformerFFNDesc*)descBlocks[i].second.get();
      std::unique_ptr<TransformerFFNBlock> block = std::make_unique<TransformerFFNBlock>(*blockDesc);
      blocks.emplace_back(TRANSFORMER_FFN_BLOCK_KIND, std::move(block));
    }
    else if(descBlocks[i].first == PATCH_TRANSFORMER_BLOCK_KIND) {
      //KataGame fork (2026-11-03, abscls-ra93.3): hybrid3's patch block.
      PatchTransformerBlockDesc* blockDesc = (PatchTransformerBlockDesc*)descBlocks[i].second.get();
      std::unique_ptr<PatchTransformerBlock> block = std::make_unique<PatchTransformerBlock>(*blockDesc,nnX,nnY);
      blocks.emplace_back(PATCH_TRANSFORMER_BLOCK_KIND, std::move(block));
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

BlockStack::~BlockStack() {
}

size_t BlockStack::requiredConvWorkspaceElts(size_t maxBatchSize) const {
  size_t maxElts = 0;
  for(int i = 0; i<blocks.size(); i++) {
    maxElts = std::max(maxElts,blocks[i].second->requiredConvWorkspaceElts(maxBatchSize));
  }
  return maxElts;
}

void BlockStack::apply(
  ComputeHandleInternal* handle,
  ScratchBuffers* scratch,
  TENSORMAP4* trunk,
  TENSORMAP4* trunkScratch,
  CONSTTENSORMAP3* mask,
  const float* maskSum,
  float* convWorkspace
) const {
  int blockIdx = 0;
  for(auto& block : blocks) {
#ifdef DEBUG_INTERMEDIATE_VALUES
    {
      int numChannels = trunk->dimension(0);
      int nnXLen = handle->nnXLen;
      int nnYLen = handle->nnYLen;
      int batchSize = trunk->dimension(3);
      int seqLen = nnXLen * nnYLen;
      // Eigen NHWC: trunk is (C, W, H, N) col-major = [N, H, W, C] row-major = [N, S, C]
      // mask is (W, H, N) col-major = [N, S]
      eigenDebugPrint3D("EIGEN Blockstack block " + Global::intToString(blockIdx),
        trunk->data(), batchSize, seqLen, numChannels, mask->data());
    }
#endif
    block.second->apply(
      handle,
      scratch,
      trunk,
      trunkScratch,
      mask,
      maskSum,
      convWorkspace
    );
    blockIdx++;
  }
}

// --------------------------------------------------------------------------------------------------------------

struct SGFMetadataEncoder {
  const string name;

  const MatMulLayer mul1;
  const MatBiasLayer bias1;
  const ActivationLayer act1;
  const MatMulLayer mul2;
  const MatBiasLayer bias2;
  const ActivationLayer act2;
  const MatMulLayer mul3;

  SGFMetadataEncoder() = delete;
  SGFMetadataEncoder(const SGFMetadataEncoder&) = delete;
  SGFMetadataEncoder& operator=(const SGFMetadataEncoder&) = delete;

  SGFMetadataEncoder(const SGFMetadataEncoderDesc& desc)
    : name(desc.name),
      mul1(desc.mul1),
      bias1(desc.bias1),
      act1(desc.act1),
      mul2(desc.mul2),
      bias2(desc.bias2),
      act2(desc.act2),
      mul3(desc.mul3)
  {}

  void apply(
    ScratchBuffers* scratch,
    CONSTTENSORMAP2* input,
    TENSORMAP2* output
  ) const {
    int batchSize = input->dimension(1);
    SizedBuf<float*> internalBuf1(scratch->allocator, scratch->getBufSize(std::max(mul1.outChannels,mul2.outChannels)));
    SizedBuf<float*> internalBuf2(scratch->allocator, scratch->getBufSize(std::max(mul1.outChannels,mul2.outChannels)));

    TENSORMAP2 internal1(internalBuf1.buf, mul1.outChannels, batchSize);
    TENSORMAP2 internal2(internalBuf2.buf, mul2.outChannels, batchSize);

    mul1.apply(input, &internal1);
    bias1.apply(&internal1);
    act1.apply(&internal1, &internal1);
    mul2.apply(&internal1, &internal2);
    bias2.apply(&internal2);
    act2.apply(&internal2, &internal2);
    mul3.apply(&internal2, output);
  }
};

// --------------------------------------------------------------------------------------------------------------

struct Trunk {
  const string name;
  const int modelVersion;
  const int trunkNormKind;

  const ConvLayer initialConv;
  const MatMulLayer initialMatMul;
  std::unique_ptr<SGFMetadataEncoder> sgfMetadataEncoder;
  const BlockStack blocks;
  std::unique_ptr<BatchNormLayer> trunkTipBN;
  std::unique_ptr<RMSNormLayer> trunkTipRMSNorm;

  Trunk() = delete;
  Trunk(const Trunk&) = delete;
  Trunk& operator=(const Trunk&) = delete;

  Trunk(const TrunkDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      trunkNormKind(desc.trunkNormKind),
      initialConv(desc.initialConv,nnX,nnY,true),
      initialMatMul(desc.initialMatMul),
      blocks(desc.blocks,desc.numBlocks,nnX,nnY)
  {
    if(desc.trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN = std::make_unique<BatchNormLayer>(desc.trunkTipBN, desc.trunkTipActivation);
    }
    else {
      trunkTipRMSNorm = std::make_unique<RMSNormLayer>(desc.trunkTipRMSNorm, desc.trunkTipActivation.activation);
    }
    if(desc.metaEncoderVersion > 0) {
      sgfMetadataEncoder = std::make_unique<SGFMetadataEncoder>(desc.sgfMetadataEncoder);
      testAssert(sgfMetadataEncoder->mul3.outChannels == initialMatMul.outChannels);
    }
  }

  ~Trunk() {
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    return std::max(
      initialConv.requiredConvWorkspaceElts(maxBatchSize),
      blocks.requiredConvWorkspaceElts(maxBatchSize)
    );
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* input,
    CONSTTENSORMAP2* inputGlobal,
    CONSTTENSORMAP2* inputMeta,
    TENSORMAP4* trunk,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> trunkScratchBuf(scratch->allocator, scratch->getBufSizeXY(initialConv.outChannels));
    SizedBuf<float*> inputMatMulOutBuf(scratch->allocator, scratch->getBufSize(initialMatMul.outChannels));
    TENSORMAP4 trunkScratch(trunkScratchBuf.buf, initialConv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 inputMatMulOut(inputMatMulOutBuf.buf, initialMatMul.outChannels, batchSize);

    initialConv.apply(handle, input, &trunkScratch, convWorkspace, false);
    initialMatMul.apply(inputGlobal, &inputMatMulOut);
    addNCBiasInplace(&trunkScratch, &inputMatMulOut);
    if(sgfMetadataEncoder != nullptr) {
      testAssert(inputMeta != NULL);
      sgfMetadataEncoder->apply(scratch,inputMeta,&inputMatMulOut);
      addNCBiasInplace(&trunkScratch, &inputMatMulOut);
    }
    else {
      testAssert(inputMeta == NULL);
    }

    // Flip trunkBuf and trunkScratchBuf so that the result gets accumulated in trunkScratchBuf
    blocks.apply(handle,scratch,&trunkScratch,trunk,mask,maskSum,convWorkspace);
    // And now with the final normalization port it from trunkScratchBuf to trunkBuf.
    if(trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
      trunkTipBN->apply(&trunkScratch, trunk, mask);
    }
    else {
      trunkTipRMSNorm->apply(&trunkScratch, trunk, mask, maskSum);
    }
  }
};

//Enclosure fork (2026-10-21): the exported training-only outputs (ValueHeadDesc::auxVersion and
//PolicyHeadDesc::auxVersion), computed only for a batch in which a row asked for them (NNResultBuf::includeAuxOutputs),
//as the CUDA backend computes them. A head writes an output only when the model has its layers.
struct AuxOutputs {
  TENSORMAP4* trunk;       //the trunk -> 8: the 2 future positions, the 2 territory incomes, the 4 cut-edge logits
  TENSORMAP4* scoring;     //v1 -> 1: the future occupancy
  TENSORMAP2* value;       //v2 -> 12: the TD values and scores
  TENSORMAP2* sbS2;        //the pooled v1 -> the score belief's s2 (aux version 2)
  TENSORMAP2* sbMix;       //the pooled v1 -> the score belief's mixture logits
  TENSORMAP4* policy;      //p1 -> policy outputs 1-4, POLICY_CHANNELS channels each (policy aux version 1)
  TENSORMAP2* policyPass;  //the pass hidden layer -> their pass logits
};

struct PolicyHead {
  const string name;
  const int modelVersion;

  const ConvLayer p1Conv;
  const ConvLayer g1Conv;
  const BatchNormLayer g1BN;
  const MatMulLayer gpoolToBiasMul;
  const BatchNormLayer p1BN;
  const ConvLayer p2Conv;
  const MatMulLayer gpoolToPassMul;
  const MatBiasLayer gpoolToPassBias;
  const ActivationLayer passActivation;
  const MatMulLayer gpoolToPassMul2;
  //Enclosure fork: policy outputs 1-4 and their pass logits (AuxOutputs), when the model has them.
  std::unique_ptr<ConvLayer> p2ConvAux;
  std::unique_ptr<MatMulLayer> gpoolToPassMul2Aux;

  PolicyHead() = delete;
  PolicyHead(const PolicyHead&) = delete;
  PolicyHead& operator=(const PolicyHead&) = delete;

  PolicyHead(const PolicyHeadDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      p1Conv(desc.p1Conv,nnX,nnY),
      g1Conv(desc.g1Conv,nnX,nnY),
      g1BN(desc.g1BN,desc.g1Activation),
      gpoolToBiasMul(desc.gpoolToBiasMul),
      p1BN(desc.p1BN,desc.p1Activation),
      p2Conv(desc.p2Conv,nnX,nnY),
      gpoolToPassMul(desc.gpoolToPassMul),
      gpoolToPassBias(desc.gpoolToPassBias),
      passActivation(desc.passActivation),
      gpoolToPassMul2(desc.gpoolToPassMul2)
  {
    if(desc.auxVersion >= 1) {
      p2ConvAux = std::make_unique<ConvLayer>(desc.p2ConvAux,nnX,nnY);
      gpoolToPassMul2Aux = std::make_unique<MatMulLayer>(desc.gpoolToPassMul2Aux);
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,p1Conv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,g1Conv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,p2Conv.requiredConvWorkspaceElts(maxBatchSize));
    if(p2ConvAux != nullptr)
      maxElts = std::max(maxElts,p2ConvAux->requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* trunk,
    TENSORMAP2* policyPass,
    TENSORMAP4* policy,
    const AuxOutputs* aux,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> p1OutBuf(scratch->allocator, scratch->getBufSizeXY(p1Conv.outChannels));
    SizedBuf<float*> p1Out2Buf(scratch->allocator, scratch->getBufSizeXY(p1Conv.outChannels));
    SizedBuf<float*> g1OutBuf(scratch->allocator, scratch->getBufSizeXY(g1Conv.outChannels));
    SizedBuf<float*> g1Out2Buf(scratch->allocator, scratch->getBufSizeXY(g1Conv.outChannels));
    SizedBuf<float*> g1ConcatBuf(scratch->allocator, scratch->getBufSize(g1Conv.outChannels*3));
    SizedBuf<float*> g1BiasBuf(scratch->allocator, scratch->getBufSize(p1Conv.outChannels));
    SizedBuf<float*> p1PassBuf(scratch->allocator, scratch->getBufSize(p1Conv.outChannels));
    TENSORMAP4 p1Out(p1OutBuf.buf, p1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 p1Out2(p1Out2Buf.buf, p1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 g1Out(g1OutBuf.buf, g1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 g1Out2(g1Out2Buf.buf, g1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 g1Concat(g1ConcatBuf.buf, g1Conv.outChannels*3, batchSize);
    TENSORMAP2 g1Bias(g1BiasBuf.buf, p1Conv.outChannels, batchSize);
    TENSORMAP2 p1Pass(p1PassBuf.buf, p1Conv.outChannels, batchSize);

    p1Conv.apply(handle, trunk, &p1Out, convWorkspace, false);
    g1Conv.apply(handle, trunk, &g1Out, convWorkspace, false);
    g1BN.apply(&g1Out, &g1Out2, mask);
    poolRowsGPool(&g1Out2, &g1Concat, mask, maskSum);
    gpoolToBiasMul.apply(&g1Concat, &g1Bias);
    addNCBiasInplace(&p1Out, &g1Bias);
    p1BN.apply(&p1Out, &p1Out2, mask);
    p2Conv.apply(handle, &p1Out2, policy, convWorkspace, false);
    //Enclosure fork: policy outputs 1-4 from the same features, and their pass logits from the pass hidden layer.
    const bool wantPolicyAux = aux != NULL && p2ConvAux != nullptr;
    if(wantPolicyAux)
      p2ConvAux->apply(handle, &p1Out2, aux->policy, convWorkspace, false);

    if(modelVersion >= 15) {
      gpoolToPassMul.apply(&g1Concat, &p1Pass);
      gpoolToPassBias.apply(&p1Pass);
      passActivation.apply(&p1Pass, &p1Pass);
      gpoolToPassMul2.apply(&p1Pass, policyPass);
      if(wantPolicyAux)
        gpoolToPassMul2Aux->apply(&p1Pass, aux->policyPass);
    }
    else {
      gpoolToPassMul.apply(&g1Concat, policyPass);
    }
  }
};

//KataGame fork (2026-10-29): AZdb's intrinsic value head (ValueHeadDesc::intrinsicHead), RGSC's head shape with two
//outputs, as the CUDA backend computes it: conv, norm and activation, the value head's pooling, a hidden layer, then
//the outputs A and B.
struct IntrinsicHead {
  const ConvLayer conv1;
  const BatchNormLayer bn1;
  const MatMulLayer mul2;
  const MatBiasLayer bias2;
  const ActivationLayer act2;
  const MatMulLayer mul3;
  const MatBiasLayer bias3;

  IntrinsicHead(const RegretHeadDesc& desc, int nnX, int nnY)
    : conv1(desc.conv1,nnX,nnY),
      bn1(desc.bn1,desc.act1),
      mul2(desc.mul2),
      bias2(desc.bias2),
      act2(desc.act2),
      mul3(desc.mul3),
      bias3(desc.bias3)
  {}

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* trunk,
    TENSORMAP2* out,
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> h1OutBuf(scratch->allocator, scratch->getBufSizeXY(conv1.outChannels));
    SizedBuf<float*> h1Out2Buf(scratch->allocator, scratch->getBufSizeXY(conv1.outChannels));
    SizedBuf<float*> h1MeanBuf(scratch->allocator, scratch->getBufSize(conv1.outChannels*3));
    SizedBuf<float*> h2OutBuf(scratch->allocator, scratch->getBufSize(mul2.outChannels));
    TENSORMAP4 h1Out(h1OutBuf.buf, conv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 h1Out2(h1Out2Buf.buf, conv1.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 h1Mean(h1MeanBuf.buf, conv1.outChannels*3, batchSize);
    TENSORMAP2 h2Out(h2OutBuf.buf, mul2.outChannels, batchSize);

    conv1.apply(handle, trunk, &h1Out, convWorkspace, false);
    bn1.apply(&h1Out, &h1Out2, mask);
    poolRowsValueHead(&h1Out2, &h1Mean, maskSum);
    mul2.apply(&h1Mean, &h2Out);
    bias2.apply(&h2Out);
    act2.apply(&h2Out, &h2Out);
    mul3.apply(&h2Out, out);
    bias3.apply(out);
  }
};

struct ValueHead {
  const string name;
  const int modelVersion;

  const ConvLayer v1Conv;
  const BatchNormLayer v1BN;
  const MatMulLayer v2Mul;
  const MatBiasLayer v2Bias;
  const ActivationLayer v2Activation;
  const MatMulLayer v3Mul;
  const MatBiasLayer v3Bias;
  const MatMulLayer sv3Mul;
  const MatBiasLayer sv3Bias;
  const ConvLayer vOwnershipConv;
  //Enclosure fork: the training-only outputs (AuxOutputs), when the model has them.
  std::unique_ptr<ConvLayer> auxTrunkConv;
  std::unique_ptr<ConvLayer> auxScoringConv;
  std::unique_ptr<MatMulLayer> auxValueMul;
  std::unique_ptr<MatBiasLayer> auxValueBias;
  std::unique_ptr<MatMulLayer> sbS2Mul;
  std::unique_ptr<MatBiasLayer> sbS2Bias;
  std::unique_ptr<MatMulLayer> sbMixMul;
  std::unique_ptr<MatBiasLayer> sbMixBias;
  //KataGame fork: AZdb's intrinsic value head, when the model has it.
  std::unique_ptr<IntrinsicHead> intrinsicHead;
  //KataGame fork (abscls-shfz.49): the ending head, when the model has it.
  std::unique_ptr<MatMulLayer> endingMul;
  std::unique_ptr<MatBiasLayer> endingBias;

  ValueHead() = delete;
  ValueHead(const ValueHead&) = delete;
  ValueHead& operator=(const ValueHead&) = delete;

  ValueHead(const ValueHeadDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      v1Conv(desc.v1Conv,nnX,nnY),
      v1BN(desc.v1BN,desc.v1Activation),
      v2Mul(desc.v2Mul),
      v2Bias(desc.v2Bias),
      v2Activation(desc.v2Activation),
      v3Mul(desc.v3Mul),
      v3Bias(desc.v3Bias),
      sv3Mul(desc.sv3Mul),
      sv3Bias(desc.sv3Bias),
      vOwnershipConv(desc.vOwnershipConv,nnX,nnY)
  {
    if(desc.auxVersion >= 1) {
      auxTrunkConv = std::make_unique<ConvLayer>(desc.auxTrunkConv,nnX,nnY);
      auxScoringConv = std::make_unique<ConvLayer>(desc.auxScoringConv,nnX,nnY);
      auxValueMul = std::make_unique<MatMulLayer>(desc.auxValueMul);
      auxValueBias = std::make_unique<MatBiasLayer>(desc.auxValueBias);
    }
    if(desc.auxVersion >= 2) {
      sbS2Mul = std::make_unique<MatMulLayer>(desc.sbS2Mul);
      sbS2Bias = std::make_unique<MatBiasLayer>(desc.sbS2Bias);
      sbMixMul = std::make_unique<MatMulLayer>(desc.sbMixMul);
      sbMixBias = std::make_unique<MatBiasLayer>(desc.sbMixBias);
    }
    if(desc.intrinsicVersion >= 1)
      intrinsicHead = std::make_unique<IntrinsicHead>(desc.intrinsicHead,nnX,nnY);
    if(desc.endingVersion >= 1) {
      endingMul = std::make_unique<MatMulLayer>(desc.endingMul);
      endingBias = std::make_unique<MatBiasLayer>(desc.endingBias);
    }
  }

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,v1Conv.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,vOwnershipConv.requiredConvWorkspaceElts(maxBatchSize));
    if(auxTrunkConv != nullptr) {
      maxElts = std::max(maxElts,auxTrunkConv->requiredConvWorkspaceElts(maxBatchSize));
      maxElts = std::max(maxElts,auxScoringConv->requiredConvWorkspaceElts(maxBatchSize));
    }
    if(intrinsicHead != nullptr)
      maxElts = std::max(maxElts,intrinsicHead->conv1.requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* trunk,
    TENSORMAP2* value,
    TENSORMAP2* scoreValue,
    TENSORMAP4* ownership,
    const AuxOutputs* aux,
    TENSORMAP2* intrinsic,  //KataGame fork: AZdb's outputs A and B, NULL unless the model has the head
    TENSORMAP2* ending,  //KataGame fork (abscls-shfz.49): the ending head's logits, NULL unless the model has the head
    CONSTTENSORMAP3* mask,
    const float* maskSum,
    float* convWorkspace
  ) const {
    int batchSize = trunk->dimension(3);
    SizedBuf<float*> v1OutBuf(scratch->allocator, scratch->getBufSizeXY(v1Conv.outChannels));
    SizedBuf<float*> v1Out2Buf(scratch->allocator, scratch->getBufSizeXY(v1Conv.outChannels));
    SizedBuf<float*> v1MeanBuf(scratch->allocator, scratch->getBufSize(v1Conv.outChannels*3));
    SizedBuf<float*> v2OutBuf(scratch->allocator, scratch->getBufSize(v2Mul.outChannels));

    TENSORMAP4 v1Out(v1OutBuf.buf, v1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP4 v1Out2(v1Out2Buf.buf, v1Conv.outChannels, handle->nnXLen, handle->nnYLen, batchSize);
    TENSORMAP2 v1Mean(v1MeanBuf.buf, v1Conv.outChannels*3, batchSize);
    TENSORMAP2 v2Out(v2OutBuf.buf, v2Mul.outChannels, batchSize);

    v1Conv.apply(handle, trunk, &v1Out, convWorkspace, false);
    v1BN.apply(&v1Out, &v1Out2, mask);
    poolRowsValueHead(&v1Out2, &v1Mean, maskSum);
    v2Mul.apply(&v1Mean, &v2Out);
    v2Bias.apply(&v2Out);
    v2Activation.apply(&v2Out, &v2Out);
    v3Mul.apply(&v2Out, value);
    v3Bias.apply(value);

    sv3Mul.apply(&v2Out, scoreValue);
    sv3Bias.apply(scoreValue);

    vOwnershipConv.apply(handle, &v1Out2, ownership, convWorkspace, false);

    //Enclosure fork: the training-only outputs, as the CUDA backend's ValueHead computes them (aux is given only to a
    //model that has them).
    if(aux != NULL) {
      auxTrunkConv->apply(handle, trunk, aux->trunk, convWorkspace, false);
      auxScoringConv->apply(handle, &v1Out2, aux->scoring, convWorkspace, false);
      auxValueMul->apply(&v2Out, aux->value);
      auxValueBias->apply(aux->value);
    }
    if(aux != NULL && sbS2Mul != nullptr) {
      sbS2Mul->apply(&v1Mean, aux->sbS2);
      sbS2Bias->apply(aux->sbS2);
      sbMixMul->apply(&v1Mean, aux->sbMix);
      sbMixBias->apply(aux->sbMix);
    }
    //KataGame fork: AZdb's intrinsic value head, at every evaluation (self-play records it at the roots for the
    //training rows, and the search will read it at its leaves).
    if(intrinsic != NULL)
      intrinsicHead->apply(handle, scratch, trunk, intrinsic, mask, maskSum, convWorkspace);
    //KataGame fork (abscls-shfz.49): the ending head's logits from v2 (model_pytorch's linear_ending of outv2).
    if(ending != NULL) {
      endingMul->apply(&v2Out, ending);
      endingBias->apply(ending);
    }
  }
};


// Model and Buffer I/O ------------------------------------------------------------------------------------------------

struct Model {
  const string name;
  const int modelVersion;
  const int numInputChannels;
  const int numInputGlobalChannels;
  const int numInputMetaChannels;
  const int numPolicyChannels;
  const int numValueChannels;
  const int numScoreValueChannels;
  const int numOwnershipChannels;

  const Trunk trunk;
  const PolicyHead policyHead;
  const ValueHead valueHead;

  Model() = delete;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  Model(const ModelDesc& desc, int nnX, int nnY)
    : name(desc.name),
      modelVersion(desc.modelVersion),
      numInputChannels(desc.numInputChannels),
      numInputGlobalChannels(desc.numInputGlobalChannels),
      numInputMetaChannels(desc.numInputMetaChannels),
      numPolicyChannels(desc.numPolicyChannels),
      numValueChannels(desc.numValueChannels),
      numScoreValueChannels(desc.numScoreValueChannels),
      numOwnershipChannels(desc.numOwnershipChannels),
      trunk(desc.trunk,nnX,nnY),
      policyHead(desc.policyHead,nnX,nnY),
      valueHead(desc.valueHead,nnX,nnY)
  {}

  size_t requiredConvWorkspaceElts(size_t maxBatchSize) const {
    size_t maxElts = 0;
    maxElts = std::max(maxElts,trunk.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,policyHead.requiredConvWorkspaceElts(maxBatchSize));
    maxElts = std::max(maxElts,valueHead.requiredConvWorkspaceElts(maxBatchSize));
    return maxElts;
  }

  void apply(
    ComputeHandleInternal* handle,
    ScratchBuffers* scratch,
    CONSTTENSORMAP4* input,
    CONSTTENSORMAP2* inputGlobal,
    CONSTTENSORMAP2* inputMeta,
    TENSORMAP4* trunkBuf,

    TENSORMAP2* policyPass,
    TENSORMAP4* policy,

    TENSORMAP2* value,
    TENSORMAP2* scoreValue,
    TENSORMAP4* ownership,
    const AuxOutputs* aux,  //Enclosure fork: the training-only outputs, NULL unless a row asks and the model has them
    TENSORMAP2* intrinsic,  //KataGame fork: AZdb's outputs A and B, NULL unless the model has the head
    TENSORMAP2* ending,  //KataGame fork (abscls-shfz.49): the ending head's logits, NULL unless the model has the head

    TENSORMAP3* mask,
    float* maskSum,
    float* convWorkspace
  ) const {
    *mask = input->chip(0,0);
    computeMaskSum(mask,maskSum);

    trunk.apply(
      handle,
      scratch,
      input,
      inputGlobal,
      inputMeta,
      trunkBuf,
      mask,
      maskSum,
      convWorkspace
    );
    policyHead.apply(
      handle,
      scratch,
      trunkBuf,
      policyPass,
      policy,
      aux,
      mask,
      maskSum,
      convWorkspace
    );
    valueHead.apply(
      handle,
      scratch,
      trunkBuf,
      value,
      scoreValue,
      ownership,
      aux,
      intrinsic,
      ending,
      mask,
      maskSum,
      convWorkspace
    );
  }
};

//--------------------------------------------------------------

struct Buffers {
  TENSOR4 trunk;

  TENSOR2 policyPass;
  TENSOR4 policy;

  TENSOR2 value;
  TENSOR2 scoreValue;
  TENSOR4 ownership;
  TENSOR2 intrinsic;  //KataGame fork: AZdb's outputs A and B, 0 channels without the head
  TENSOR2 ending;  //KataGame fork (abscls-shfz.49): the ending head's logits, 0 channels without the head

  TENSOR3 mask;
  vector<float> maskSum;
  vector<float> convWorkspace;

  Buffers(
    const ModelDesc& desc,
    const Model& m,
    int maxBatchSize,
    int nnXLen,
    int nnYLen
  ) :
    trunk(desc.trunk.trunkNumChannels, nnXLen, nnYLen, maxBatchSize),

    policyPass(desc.numPolicyChannels, maxBatchSize),
    policy(desc.numPolicyChannels * NNPos::POLICY_CHANNELS, nnXLen, nnYLen, maxBatchSize),  //Enclosure fork: channels per output

    value(desc.numValueChannels, maxBatchSize),
    scoreValue(desc.numScoreValueChannels, maxBatchSize),
    ownership(desc.numOwnershipChannels, nnXLen, nnYLen, maxBatchSize),
    intrinsic(desc.valueHead.intrinsicVersion >= 1 ? desc.valueHead.intrinsicHead.mul3.outChannels : 0, maxBatchSize),
    ending(desc.valueHead.endingVersion >= 1 ? desc.valueHead.endingMul.outChannels : 0, maxBatchSize),

    mask(nnXLen, nnYLen, maxBatchSize),
    maskSum(maxBatchSize),
    convWorkspace(m.requiredConvWorkspaceElts(maxBatchSize))
  {}
};

//--------------------------------------------------------------

struct InputBuffers {
  int maxBatchSize;

  size_t singleInputElts;
  size_t singleInputGlobalElts;
  size_t singleInputMetaElts;

  size_t singlePolicyPassResultElts;
  size_t singlePolicyResultElts;
  size_t singleValueResultElts;
  size_t singleScoreValueResultElts;
  size_t singleOwnershipResultElts;

  std::vector<float> spatialInput;
  std::vector<float> globalInput;
  std::vector<float> metaInput;

  InputBuffers(const LoadedModel* loadedModel, int maxBatchSz, int nnXLen, int nnYLen) {
    const ModelDesc& m = loadedModel->modelDesc;

    maxBatchSize = maxBatchSz;
    singleInputElts = m.numInputChannels * nnXLen * nnYLen;
    singleInputGlobalElts = m.numInputGlobalChannels;
    singleInputMetaElts = m.numInputMetaChannels;

    singlePolicyPassResultElts = (size_t)(m.numPolicyChannels);
    singlePolicyResultElts = (size_t)(m.numPolicyChannels * NNPos::POLICY_CHANNELS * nnXLen * nnYLen);
    singleValueResultElts = (size_t)m.numValueChannels;
    singleScoreValueResultElts = (size_t)m.numScoreValueChannels;
    singleOwnershipResultElts = (size_t)m.numOwnershipChannels * nnXLen * nnYLen;

    testAssert(NNModelVersion::getNumSpatialFeatures(m.modelVersion) == m.numInputChannels);
    testAssert(NNModelVersion::getNumGlobalFeatures(m.modelVersion) == m.numInputGlobalChannels);
    if(m.numInputMetaChannels > 0) {
      testAssert(SGFMetadata::METADATA_INPUT_NUM_CHANNELS == m.numInputMetaChannels);
    }

    spatialInput = vector<float>(m.numInputChannels * nnXLen * nnYLen * maxBatchSize);
    globalInput = vector<float>(m.numInputGlobalChannels * maxBatchSize);
    if(m.numInputMetaChannels > 0)
      metaInput = vector<float>(m.numInputMetaChannels * maxBatchSize);
    else
      metaInput = vector<float>(1);
  }

  ~InputBuffers() { }

  InputBuffers() = delete;
  InputBuffers(const InputBuffers&) = delete;
  InputBuffers& operator=(const InputBuffers&) = delete;
};

InputBuffers* NeuralNet::createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  return new InputBuffers(loadedModel, maxBatchSize, nnXLen, nnYLen);
}
void NeuralNet::freeInputBuffers(InputBuffers* inputBuffers) {
  delete inputBuffers;
}


// NeuralNet -----------------------------------------------------------------------------------------------------------

void NeuralNet::globalInitialize() {
  // no-op for cpu
}

void NeuralNet::globalCleanup() {
  // no-op for cpu
}


//------------------------------------------------------------------------------

ComputeContext* NeuralNet::createComputeContext(
  const std::vector<int>& gpuIdxs,
  Logger* logger,
  int nnXLen,
  int nnYLen,
  const string& homeDataDirOverride,
  enabled_t useFP16Mode,
  const LoadedModel* loadedModel,
  ConfigParser& cfg
) {
  (void)gpuIdxs;
  (void)logger;
  (void)homeDataDirOverride;
  (void)loadedModel;
  (void)cfg;

  bool useFP16 = useFP16Mode == enabled_t::True ? true : false;

  if(useFP16)
    throw StringError("Eigen backend: useFP16 = true not supported");

  ComputeContext* context = new ComputeContext(nnXLen,nnYLen);
  return context;
}

void NeuralNet::freeComputeContext(ComputeContext* computeContext) {
  delete computeContext;
}

//Enclosure fork (2026-10-21): the heads compute the exported training-only outputs (AuxOutputs) when a row asks.
bool NeuralNet::computesAuxOutputs(const ComputeContext* computeContext) {
  (void)computeContext;
  return true;
}

//KataGame fork (2026-10-29): the heads compute AZdb's intrinsic value head at every evaluation.
bool NeuralNet::computesIntrinsicHead(const ComputeContext* computeContext) {
  (void)computeContext;
  return true;
}

//KataGame fork (abscls-shfz.49): the heads compute the ending head at every evaluation of a model that has it.
bool NeuralNet::computesEndingHead(const ComputeContext* computeContext) {
  (void)computeContext;
  return true;
}

//------------------------------------------------------------------------------

struct ComputeHandle {
  ComputeContext* context;
  bool inputsUseNHWC;
  ComputeHandleInternal handleInternal;
  const std::string modelCacheKey;
  std::shared_ptr<const Model> model;
  std::unique_ptr<ScratchBuffers> scratch;
  std::unique_ptr<Buffers> buffers;

  ComputeHandle() = delete;
  ComputeHandle(const ComputeHandle&) = delete;
  ComputeHandle& operator=(const ComputeHandle&) = delete;

  ComputeHandle(ComputeContext* ctx, const LoadedModel& loadedModel, int maxBatchSize, bool iNHWC)
    : context(ctx),
      inputsUseNHWC(iNHWC),
      handleInternal(ctx),
      modelCacheKey(loadedModel.modelDesc.name + "-" + loadedModel.modelDesc.sha256),
      model(nullptr)
  {
    {
      std::lock_guard<std::mutex> lock(context->cachedModelsMutex);
      if(context->cachedModels.find(modelCacheKey) == context->cachedModels.end()) {
        context->cachedModels[modelCacheKey] = std::make_shared<const Model>(loadedModel.modelDesc,context->nnXLen,context->nnYLen);
      }
      model = context->cachedModels[modelCacheKey];
      context->cachedModelsRefCount[modelCacheKey] += 1;
    }

    scratch = std::make_unique<ScratchBuffers>(maxBatchSize,context->nnXLen,context->nnYLen);
    buffers = std::make_unique<Buffers>(loadedModel.modelDesc,*model,maxBatchSize,context->nnXLen,context->nnYLen);
  }

  ~ComputeHandle() {
    std::lock_guard<std::mutex> lock(context->cachedModelsMutex);
    context->cachedModelsRefCount[modelCacheKey] -= 1;
    assert(context->cachedModelsRefCount[modelCacheKey] >= 0);
    if(context->cachedModelsRefCount[modelCacheKey] == 0) {
      context->cachedModelsRefCount.erase(modelCacheKey);
      context->cachedModels.erase(modelCacheKey);
    }
  }
};

ComputeHandle* NeuralNet::createComputeHandle(
  ComputeContext* context,
  const LoadedModel* loadedModel,
  Logger* logger,
  int maxBatchSize,
  bool requireExactNNLen,
  bool inputsUseNHWC,
  int gpuIdxForThisThread,
  int serverThreadIdx
) {
  if(logger != NULL) {
    logger->write("Eigen (CPU) backend thread " + Global::intToString(serverThreadIdx) + ": Model version " + Global::intToString(loadedModel->modelDesc.modelVersion));
    logger->write("Eigen (CPU) backend thread " + Global::intToString(serverThreadIdx) + ": Model name: " + loadedModel->modelDesc.name + " (" + loadedModel->modelDesc.getShortInfoString() + ")");
  }

  (void)requireExactNNLen; //We don't bother with mask optimizations if we know exact sizes right now.
  (void)gpuIdxForThisThread; //Doesn't matter

  if(!inputsUseNHWC)
    throw StringError("Eigen backend: inputsUseNHWC = false unsupported");
  return new ComputeHandle(context, *loadedModel, maxBatchSize, inputsUseNHWC);
}

void NeuralNet::freeComputeHandle(ComputeHandle* gpuHandle) {
  delete gpuHandle;
}

bool NeuralNet::isUsingFP16(const ComputeHandle* handle) {
  (void)handle;
  return false;
}

bool NeuralNet::setIsWarmup(const ComputeHandle* handle, bool isWarmup) {
  (void)handle;
  (void)isWarmup;
  return false;
}

NeuralNet::WarmupConfig NeuralNet::getWarmupConfig(const ComputeHandle* handle) {
  (void)handle;
  return WarmupConfig();
}

void NeuralNet::getOutput(
  ComputeHandle* computeHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs
) {
  assert(numBatchEltsFilled <= inputBuffers->maxBatchSize);
  assert(numBatchEltsFilled > 0);
  const int batchSize = numBatchEltsFilled;
  const int nnXLen = computeHandle->context->nnXLen;
  const int nnYLen = computeHandle->context->nnYLen;
  const int modelVersion = computeHandle->model->modelVersion;

  const int numSpatialFeatures = NNModelVersion::getNumSpatialFeatures(modelVersion);
  const int numGlobalFeatures = NNModelVersion::getNumGlobalFeatures(modelVersion);
  const int numMetaFeatures = inputBuffers->singleInputMetaElts;
  assert(numSpatialFeatures == computeHandle->model->numInputChannels);
  assert(numSpatialFeatures * nnXLen * nnYLen == inputBuffers->singleInputElts);
  assert(numGlobalFeatures == inputBuffers->singleInputGlobalElts);
  const int numPolicyChannels = computeHandle->model->numPolicyChannels;

  for(int nIdx = 0; nIdx<batchSize; nIdx++) {
    float* rowSpatialInput = inputBuffers->spatialInput.data() + (inputBuffers->singleInputElts * nIdx);
    float* rowGlobalInput = inputBuffers->globalInput.data() + (inputBuffers->singleInputGlobalElts * nIdx);
    float* rowMetaInput = inputBuffers->metaInput.data() + (inputBuffers->singleInputMetaElts * nIdx);

    const float* rowGlobal = inputBufs[nIdx]->rowGlobalBuf.data();
    const float* rowSpatial = inputBufs[nIdx]->spatialRowFloats((int)inputBuffers->singleInputElts);
    const float* rowMeta = inputBufs[nIdx]->rowMetaBuf.data();
    const bool hasRowMeta = inputBufs[nIdx]->hasRowMeta;
    std::copy(rowGlobal,rowGlobal+numGlobalFeatures,rowGlobalInput);
    if(numMetaFeatures > 0) {
      testAssert(rowMeta != NULL);
      testAssert(hasRowMeta);
      std::copy(rowMeta,rowMeta+numMetaFeatures,rowMetaInput);
    }
    else {
      testAssert(!hasRowMeta);
    }
    //Enclosure fork: NNEvaluator applies symmetries to the position; planes are never transformed here.
    testAssert(inputBufs[nIdx]->symmetry == 0);
    SymmetryHelpers::copyInputsWithSymmetry(rowSpatial, rowSpatialInput, 1, nnYLen, nnXLen, numSpatialFeatures, computeHandle->inputsUseNHWC, inputBufs[nIdx]->symmetry);
  }

  Buffers& buffers = *(computeHandle->buffers);

  CONSTTENSORMAP4 input(inputBuffers->spatialInput.data(), numSpatialFeatures, nnXLen, nnYLen, batchSize);
  CONSTTENSORMAP2 inputGlobal(inputBuffers->globalInput.data(), numGlobalFeatures, batchSize);
  CONSTTENSORMAP2 inputMeta(inputBuffers->metaInput.data(), numMetaFeatures, batchSize);

#define MAP4(NAME) TENSORMAP4 NAME(buffers.NAME.data(), buffers.NAME.dimension(0), buffers.NAME.dimension(1), buffers.NAME.dimension(2), batchSize)
#define MAP3(NAME) TENSORMAP3 NAME(buffers.NAME.data(), buffers.NAME.dimension(0), buffers.NAME.dimension(1), batchSize)
#define MAP2(NAME) TENSORMAP2 NAME(buffers.NAME.data(), buffers.NAME.dimension(0), batchSize)

  MAP4(trunk);
  MAP2(policyPass);
  MAP4(policy);
  MAP2(value);
  MAP2(scoreValue);
  MAP4(ownership);
  MAP2(intrinsic);
  MAP2(ending);
  MAP3(mask);
  vector<float>& maskSum = buffers.maskSum;
  computeMaskSum(&mask,maskSum.data());
  vector<float>& convWorkspace = buffers.convWorkspace;

  //Enclosure fork (2026-10-21): the training-only outputs, when a row of the batch asked for them (NNEvaluator then
  //gives the row an auxMap), in buffers of this batch only. NHWC, as the other outputs.
  const ValueHead& valueHead = computeHandle->model->valueHead;
  const PolicyHead& policyHead = computeHandle->model->policyHead;
  bool wantAux = false;
  for(int row = 0; row < batchSize; row++)
    wantAux = wantAux || outputs[row]->auxMap != NULL;
  wantAux = wantAux && valueHead.auxTrunkConv != nullptr;
  const int xy = nnXLen * nnYLen;
  const int numAuxTrunk = wantAux ? valueHead.auxTrunkConv->outChannels : 0;
  const int numAuxValues = wantAux ? valueHead.auxValueMul->outChannels : 0;
  const int numSbS2 = wantAux && valueHead.sbS2Mul != nullptr ? valueHead.sbS2Mul->outChannels : 0;
  const int numSbMix = wantAux && valueHead.sbMixMul != nullptr ? valueHead.sbMixMul->outChannels : 0;
  const int numPolicyAux = wantAux && policyHead.p2ConvAux != nullptr ? policyHead.p2ConvAux->outChannels : 0;
  const int numPolicyPassAux = numPolicyAux > 0 ? policyHead.gpoolToPassMul2Aux->outChannels : 0;
  testAssert(!wantAux || numAuxTrunk + 1 == NNOutput::NUM_AUX_MAP_CHANNELS);
  testAssert(!wantAux || numAuxValues == NNOutput::NUM_AUX_VALUES);
  testAssert(numPolicyAux == numPolicyPassAux * NNPos::POLICY_CHANNELS);
  vector<float> auxTrunkData((size_t)batchSize * numAuxTrunk * xy);
  vector<float> auxScoringData(wantAux ? (size_t)batchSize * xy : 0);
  vector<float> auxValueData((size_t)batchSize * numAuxValues), sbS2Data((size_t)batchSize * numSbS2);
  vector<float> sbMixData((size_t)batchSize * numSbMix), policyAuxData((size_t)batchSize * numPolicyAux * xy);
  vector<float> policyPassAuxData((size_t)batchSize * numPolicyPassAux);
  TENSORMAP4 auxTrunk(auxTrunkData.data(), numAuxTrunk, nnXLen, nnYLen, batchSize);
  TENSORMAP4 auxScoring(auxScoringData.data(), wantAux ? 1 : 0, nnXLen, nnYLen, batchSize);
  TENSORMAP2 auxValue(auxValueData.data(), numAuxValues, batchSize);
  TENSORMAP2 sbS2(sbS2Data.data(), numSbS2, batchSize);
  TENSORMAP2 sbMix(sbMixData.data(), numSbMix, batchSize);
  TENSORMAP4 policyAux(policyAuxData.data(), numPolicyAux, nnXLen, nnYLen, batchSize);
  TENSORMAP2 policyPassAux(policyPassAuxData.data(), numPolicyPassAux, batchSize);
  const AuxOutputs aux = {&auxTrunk, &auxScoring, &auxValue, &sbS2, &sbMix, &policyAux, &policyPassAux};

  computeHandle->model->apply(
    &computeHandle->handleInternal,
    computeHandle->scratch.get(),
    &input,
    &inputGlobal,
    (numMetaFeatures > 0 ? &inputMeta : NULL),
    &trunk,
    &policyPass,
    &policy,
    &value,
    &scoreValue,
    &ownership,
    wantAux ? &aux : NULL,
    valueHead.intrinsicHead != nullptr ? &intrinsic : NULL,
    valueHead.endingMul != nullptr ? &ending : NULL,
    &mask,
    maskSum.data(),
    convWorkspace.data()
  );

  assert(inputBuffers->singlePolicyPassResultElts == numPolicyChannels);
  assert(inputBuffers->singlePolicyResultElts == numPolicyChannels * NNPos::POLICY_CHANNELS * nnXLen * nnYLen);

  assert(outputs.size() == batchSize);

  float* policyPassData = policyPass.data();
  float* policyData = policy.data();
  float* valueData = value.data();
  float* scoreValueData = scoreValue.data();
  float* ownershipData = ownership.data();

  for(int row = 0; row < batchSize; row++) {
    NNOutput* output = outputs[row];
    assert(output->nnXLen == nnXLen);
    assert(output->nnYLen == nnYLen);
    float policyOptimism = (float)inputBufs[row]->policyOptimism;

    const float* policyPassSrcBuf = policyPassData + row * numPolicyChannels;
    const int K = NNPos::POLICY_CHANNELS;
    const float* policySrcBuf = policyData + row * numPolicyChannels * K * nnXLen * nnYLen;
    float* policyProbs = output->policyDense;  //Enclosure fork: the in-flight dense policy (compact policy storage)

    // These are in logits, the client does the postprocessing to turn them into
    // policy probabilities and white game outcome probabilities
    // Also we don't fill in the nnHash here either
    // Handle version >= 12 policy optimism
    //Enclosure fork: for the policy channel k, channel = output * K + k, and policy entry (y * nnXLen + x) * K + k.
    //Symmetries are applied by NNEvaluator, so the backend copies straight through.
    if(numPolicyChannels == 2 || (numPolicyChannels == 4 && modelVersion >= 16)) {
      // Eigen is all NHWC
      for(int i = 0; i<nnXLen*nnYLen; i++) {
        const float* src = policySrcBuf + i * numPolicyChannels * K;
        for(int k = 0; k < K; k++) {
          float p = src[k];
          float pOpt = src[K + k];
          policyProbs[i * K + k] = p + (pOpt-p) * policyOptimism;
        }
      }
      policyProbs[nnXLen*nnYLen*K] = policyPassSrcBuf[0] + (policyPassSrcBuf[1] - policyPassSrcBuf[0]) * policyOptimism;
    }
    else {
      assert(numPolicyChannels == 1);
      std::copy(policySrcBuf, policySrcBuf + nnXLen*nnYLen*K, policyProbs);
      policyProbs[nnXLen*nnYLen*K] = policyPassSrcBuf[0];
    }

    int numValueChannels = computeHandle->model->numValueChannels;
    assert(numValueChannels == 3);
    output->whiteWinProb = valueData[row * numValueChannels];
    output->whiteLossProb = valueData[row * numValueChannels + 1];
    output->whiteNoResultProb = valueData[row * numValueChannels + 2];

    //As above, these are NOT actually from white's perspective, but rather the player to move.
    //As usual the client does the postprocessing.
    if(output->whiteOwnerMap != NULL) {
      const float* ownershipSrcBuf = ownershipData + row * nnXLen * nnYLen;
      assert(computeHandle->model->numOwnershipChannels == 1);
      SymmetryHelpers::copyOutputsWithSymmetry(ownershipSrcBuf, output->whiteOwnerMap, 1, nnYLen, nnXLen, inputBufs[row]->symmetry);
    }

    //Enclosure fork: the training-only outputs, raw, in NNOutput's layouts as the CUDA backend writes them (NNEvaluator
    //maps, scales and finishes them): auxMap channel by channel, the trunk's 8 then the occupancy; policy outputs 1-4
    //at entry (y * nnXLen + x) * K + offset, their pass last; the score belief's s2 then its mixture logits.
    if(output->auxMap != NULL && wantAux) {
      const float* trunkAux = auxTrunkData.data() + (size_t)row * numAuxTrunk * xy;
      for(int c = 0; c < numAuxTrunk; c++)
        for(int pos = 0; pos < xy; pos++)
          output->auxMap[c * xy + pos] = trunkAux[pos * numAuxTrunk + c];
      std::copy(auxScoringData.begin() + (size_t)row * xy, auxScoringData.begin() + (size_t)(row + 1) * xy,
                output->auxMap + numAuxTrunk * xy);
      std::copy(auxValueData.begin() + (size_t)row * numAuxValues,
                auxValueData.begin() + (size_t)(row + 1) * numAuxValues, output->auxValues);
    }
    if(output->auxPolicy != NULL && numPolicyAux > 0) {
      const float* src = policyAuxData.data() + (size_t)row * numPolicyAux * xy;
      for(int a = 0; a < numPolicyPassAux; a++) {
        float* dst = output->auxPolicy + (size_t)a * NNPos::MAX_NN_POLICY_SIZE;
        for(int pos = 0; pos < xy; pos++)
          for(int k = 0; k < K; k++)
            dst[pos * K + k] = src[pos * numPolicyAux + a * K + k];
        dst[xy * K] = policyPassAuxData[(size_t)row * numPolicyPassAux + a];
      }
    }
    if(output->scoreBeliefRaw != NULL && numSbS2 > 0) {
      std::copy(sbS2Data.begin() + (size_t)row * numSbS2, sbS2Data.begin() + (size_t)(row + 1) * numSbS2,
                output->scoreBeliefRaw);
      std::copy(sbMixData.begin() + (size_t)row * numSbMix, sbMixData.begin() + (size_t)(row + 1) * numSbMix,
                output->scoreBeliefRaw + numSbS2);
    }
    //KataGame fork: AZdb's outputs A and B, raw (NNEvaluator scales them).
    output->hasIntrinsic = valueHead.intrinsicHead != nullptr;
    if(output->hasIntrinsic) {
      output->intrinsicA = intrinsic.data()[row * 2];
      output->intrinsicB = intrinsic.data()[row * 2 + 1];
    }
    //KataGame fork (abscls-shfz.49): the ending head's raw logits (NNEvaluator scales them and takes the log-softmax).
    output->hasEnding = valueHead.endingMul != nullptr;
    if(output->hasEnding) {
      testAssert(ending.dimension(0) == NNPos::ENDING_CLASSES);
      std::copy(ending.data() + (size_t)row * NNPos::ENDING_CLASSES,
                ending.data() + (size_t)(row + 1) * NNPos::ENDING_CLASSES, output->endingLogProbs);
    }

    if(modelVersion >= 9) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 6);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
      output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
      output->whiteLead = scoreValueData[row * numScoreValueChannels + 2];
      output->varTimeLeft = scoreValueData[row * numScoreValueChannels + 3];
      output->shorttermWinlossError = scoreValueData[row * numScoreValueChannels + 4];
      output->shorttermScoreError = scoreValueData[row * numScoreValueChannels + 5];
    }
    else if(modelVersion >= 8) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 4);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
      output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
      output->whiteLead = scoreValueData[row * numScoreValueChannels + 2];
      output->varTimeLeft = scoreValueData[row * numScoreValueChannels + 3];
      output->shorttermWinlossError = 0;
      output->shorttermScoreError = 0;
    }
    else if(modelVersion >= 4) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 2);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
      output->whiteScoreMeanSq = scoreValueData[row * numScoreValueChannels + 1];
      output->whiteLead = output->whiteScoreMean;
      output->varTimeLeft = 0;
      output->shorttermWinlossError = 0;
      output->shorttermScoreError = 0;
    }
    else if(modelVersion >= 3) {
      int numScoreValueChannels = computeHandle->model->numScoreValueChannels;
      assert(numScoreValueChannels == 1);
      output->whiteScoreMean = scoreValueData[row * numScoreValueChannels];
      //Version 3 neural nets don't have any second moment output, implicitly already folding it in, so we just use the mean squared
      output->whiteScoreMeanSq = output->whiteScoreMean * output->whiteScoreMean;
      output->whiteLead = output->whiteScoreMean;
      output->varTimeLeft = 0;
      output->shorttermWinlossError = 0;
      output->shorttermScoreError = 0;
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}


void NeuralNet::printDevices() {
}

std::string NeuralNet::getRuntimeBackendDetail(ConfigParser& cfg) {
  (void)cfg;
  return std::string();
}

NeuralNet::BatchPolicy NeuralNet::getBatchPolicy(ConfigParser& cfg) {
  (void)cfg;
  return NeuralNet::BatchPolicy::CpuLocal;
}

int NeuralNet::getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  // There are no devices to select - the server threads are CPU workers on the one machine - so
  // ignore any gpu/device config keys rather than letting stray ones inflate the count.
  (void)cfg;
  (void)gpuIdxByServerThread;
  return 1;
}

// FOR TESTING ---------------------------------------------------------------------------------------------------------
bool NeuralNet::testEvaluateConv(
  const ConvLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  std::vector<float>& outputBuffer
) {
  if(!useNHWC || useFP16)
    return false;
  ConvLayer layer(*desc,nnXLen,nnYLen);
  TENSORMAP4 inTensor(
    (float*)inputBuffer.data(), desc->inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 outTensorBuf(desc->outChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP4 outTensor(outTensorBuf);
  size_t convWorkspaceElts = layer.requiredConvWorkspaceElts(batchSize);
  vector<float> convWorkspace(convWorkspaceElts);

  ComputeContext ctx(nnXLen,nnYLen);
  ComputeHandleInternal handle(&ctx);
  layer.apply(&handle, &inTensor, &outTensor, convWorkspace.data(), false);

  outputBuffer.resize(outTensorBuf.size());
  memcpy(outputBuffer.data(), outTensorBuf.data(), sizeof(SCALAR) * outTensorBuf.size());
  return true;
}

// Mask should be in 'NHW' format (no "C" channel).
bool NeuralNet::testEvaluateBatchNorm(
  const BatchNormLayerDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  if(!useNHWC || useFP16)
    return false;

  ActivationLayerDesc actDesc;
  actDesc.activation = ACTIVATION_IDENTITY;

  BatchNormLayer layer(*desc,actDesc);
  TENSORMAP4 inTensor((float*)inputBuffer.data(), desc->numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP3 mask((float*)maskBuffer.data(), nnXLen, nnYLen, batchSize);
  TENSOR4 outTensorBuf(desc->numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP4 outTensor(outTensorBuf);

  layer.apply(&inTensor, &outTensor, &mask);

  outputBuffer.resize(outTensorBuf.size());
  memcpy(outputBuffer.data(), outTensorBuf.data(), sizeof(SCALAR) * outTensorBuf.size());
  return true;
}

bool NeuralNet::testEvaluateResidualBlock(
  const ResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer
) {
  if(!useNHWC || useFP16)
    return false;
  ResidualBlock block(*desc,nnXLen,nnYLen);
  TENSORMAP4 inTensor((float*)inputBuffer.data(), desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP3 mask((float*)maskBuffer.data(), nnXLen, nnYLen, batchSize);
  size_t convWorkspaceElts = block.requiredConvWorkspaceElts(batchSize);
  vector<float> convWorkspace(convWorkspaceElts);

  TENSOR4 trunkBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 trunkScratchBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 midBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 midScratchBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);

  TENSORMAP4 trunk(trunkBuf);
  TENSORMAP4 trunkScratch(trunkScratchBuf);
  TENSORMAP4 mid(midBuf);
  TENSORMAP4 midScratch(midScratchBuf);

  trunk = inTensor;

  ComputeContext ctx(nnXLen,nnYLen);
  ComputeHandleInternal handle(&ctx);
  ScratchBuffers scratch(batchSize, nnXLen, nnYLen);
  block.apply(
    &handle,
    &scratch,
    &trunk,
    &trunkScratch,
    &mask,
    NULL,
    convWorkspace.data()
  );

  outputBuffer.resize(trunk.size());
  memcpy(outputBuffer.data(), trunk.data(), sizeof(SCALAR) * trunk.size());
  return true;
}

bool NeuralNet::testEvaluateGlobalPoolingResidualBlock(
  const GlobalPoolingResidualBlockDesc* desc,
  int batchSize,
  int nnXLen,
  int nnYLen,
  bool useFP16,
  bool useNHWC,
  const std::vector<float>& inputBuffer,
  const std::vector<float>& maskBuffer,
  std::vector<float>& outputBuffer) {
  if(!useNHWC || useFP16)
    return false;

  GlobalPoolingResidualBlock block(*desc,nnXLen,nnYLen);

  TENSORMAP4 inTensor((float*)inputBuffer.data(), desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSORMAP3 mask((float*)maskBuffer.data(), nnXLen, nnYLen, batchSize);
  size_t convWorkspaceElts = block.requiredConvWorkspaceElts(batchSize);
  vector<float> convWorkspace(convWorkspaceElts);

  TENSOR4 trunkBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 trunkScratchBuf(desc->preBN.numChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 regularOutBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 regularScratchBuf(desc->finalConv.inChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 gpoolOutBuf(desc->gpoolConv.outChannels, nnXLen, nnYLen, batchSize);
  TENSOR4 gpoolOut2Buf(desc->gpoolConv.outChannels, nnXLen, nnYLen, batchSize);
  TENSOR2 gpoolConcatBuf(desc->gpoolConv.outChannels*3, batchSize);
  TENSOR2 gpoolBiasBuf(desc->gpoolToBiasMul.outChannels, batchSize);

  TENSORMAP4 trunk(trunkBuf);
  TENSORMAP4 trunkScratch(trunkScratchBuf);
  TENSORMAP4 regularOut(regularOutBuf);
  TENSORMAP4 regularScratch(regularScratchBuf);
  TENSORMAP4 gpoolOut(gpoolOutBuf);
  TENSORMAP4 gpoolOut2(gpoolOut2Buf);
  TENSORMAP2 gpoolConcat(gpoolConcatBuf);
  TENSORMAP2 gpoolBias(gpoolBiasBuf);

  std::vector<float> maskSum(batchSize);
  computeMaskSum(&mask,maskSum.data());

  trunk = inTensor;

  ComputeContext ctx(nnXLen,nnYLen);
  ComputeHandleInternal handle(&ctx);
  ScratchBuffers scratch(batchSize, nnXLen, nnYLen);
  block.apply(
    &handle,
    &scratch,
    &trunk,
    &trunkScratch,
    &mask,
    maskSum.data(),
    convWorkspace.data()
  );

  outputBuffer.resize(trunk.size());
  memcpy(outputBuffer.data(), trunk.data(), sizeof(SCALAR) * trunk.size());

  return true;
}

#ifdef ENCLOSURE_EVAL_RAW
//Enclosure fork (the threaded practice bot's CPU evaluator, games/enclosure/docs/design/22-practice-bot.md; games/enclosure/wasm/evaluator.cpp):
//the network on `rows` positions given in the ONNX graph's layouts, with getOutput's steps: the inputs NCHW, and the
//raw outputs as the graph gives them (policyPass [rows, P], policy [rows, P * K, H, W] with channel = output * K +
//policy channel, value [rows, 3], scoreValue [rows, 6], ownership [rows, 1, H, W]), so that the module decodes them as
//it decodes the GPU's (games/enclosure/wasm/jsbackend.cpp).
void enclosureEigenRawOutput(
  ComputeHandle* computeHandle, InputBuffers* inputBuffers, int rows, const float* spatialNCHW, const float* global,
  float* policyPassOut, float* policyOut, float* valueOut, float* scoreValueOut, float* ownershipOut
) {
  testAssert(rows > 0 && rows <= inputBuffers->maxBatchSize);
  testAssert(inputBuffers->singleInputMetaElts == 0);
  const int nnXLen = computeHandle->context->nnXLen;
  const int nnYLen = computeHandle->context->nnYLen;
  const int hw = nnXLen * nnYLen;
  const int C = computeHandle->model->numInputChannels;
  const int G = (int)inputBuffers->singleInputGlobalElts;
  const int P = computeHandle->model->numPolicyChannels;
  const int K = NNPos::POLICY_CHANNELS;
  const int batchSize = rows;
  //The Eigen backend is all NHWC.
  for(int n = 0; n < rows; n++)
    for(int c = 0; c < C; c++) {
      const float* src = spatialNCHW + (size_t(n) * C + c) * hw;
      float* dst = inputBuffers->spatialInput.data() + size_t(n) * hw * C + c;
      for(int i = 0; i < hw; i++)
        dst[size_t(i) * C] = src[i];
    }
  std::copy(global, global + size_t(rows) * G, inputBuffers->globalInput.data());

  Buffers& buffers = *(computeHandle->buffers);
  CONSTTENSORMAP4 input(inputBuffers->spatialInput.data(), C, nnXLen, nnYLen, batchSize);
  CONSTTENSORMAP2 inputGlobal(inputBuffers->globalInput.data(), G, batchSize);
  MAP4(trunk);
  MAP2(policyPass);
  MAP4(policy);
  MAP2(value);
  MAP2(scoreValue);
  MAP4(ownership);
  MAP3(mask);
  vector<float>& maskSum = buffers.maskSum;
  computeMaskSum(&mask,maskSum.data());
  vector<float>& convWorkspace = buffers.convWorkspace;
  computeHandle->model->apply(
    &computeHandle->handleInternal, computeHandle->scratch.get(), &input, &inputGlobal, NULL, &trunk, &policyPass,
    &policy, &value, &scoreValue, &ownership, NULL, NULL, NULL, &mask, maskSum.data(), convWorkspace.data()
  );

  std::copy(policyPass.data(), policyPass.data() + size_t(rows) * P, policyPassOut);
  for(int n = 0; n < rows; n++) {
    const float* src = policy.data() + size_t(n) * P * K * hw;  //NHWC: point, then channel
    float* dst = policyOut + size_t(n) * P * K * hw;  //NCHW: channel, then point
    for(int i = 0; i < hw; i++)
      for(int ch = 0; ch < P * K; ch++)
        dst[size_t(ch) * hw + i] = src[size_t(i) * P * K + ch];
  }
  testAssert(computeHandle->model->numValueChannels == 3);
  testAssert(computeHandle->model->numScoreValueChannels == 6);
  testAssert(computeHandle->model->numOwnershipChannels == 1);
  std::copy(value.data(), value.data() + size_t(rows) * 3, valueOut);
  std::copy(scoreValue.data(), scoreValue.data() + size_t(rows) * 6, scoreValueOut);
  std::copy(ownership.data(), ownership.data() + size_t(rows) * hw, ownershipOut);
}
#endif

#endif  // USE_EIGEN_BACKEND
