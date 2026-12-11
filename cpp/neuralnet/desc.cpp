#include "../neuralnet/desc.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <zlib.h>

#include "../core/global.h"
#include "../core/fileutils.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nninterface.h"
#include "../neuralnet/nninputs.h"

#include "../core/test.h"

using namespace std;

#if !defined(BYTE_ORDER) || (BYTE_ORDER != LITTLE_ENDIAN && BYTE_ORDER != BIG_ENDIAN)
#error Define BYTE_ORDER to be equal to either LITTLE_ENDIAN or BIG_ENDIAN
#endif

static void checkWeightFinite(float f, const string& name) {
  if(!isfinite(f))
    throw StringError(name + ": Nan or infinite neural net weight or parameter");
}
#define CHECKFINITE(x, name) \
  { checkWeightFinite((x), name); }

//For some strange reason, this function is noticeably faster than
//float x; in >> x;
static float readFloatFast(istream& in, string& tmp) {
  in >> tmp;
  char* endPtr;
  const char* cstr = tmp.c_str();
  float x = strtof(cstr,&endPtr);
  if(endPtr == cstr)
    in.setstate(ios_base::failbit);
  return x;
}

//Enclosure fork (games/enclosure/wasm, the GPU module, whose network runs outside the module): a model read with shapesOnly
//(loadFromFileMaybeGZipped) keeps its layers' shapes and drops their weights: readFloats reads past them and gives
//none. The stream being read carries the mode, so it belongs to that one read.
static int shapesOnlyIndex() {
  static const int index = std::ios_base::xalloc();
  return index;
}
static bool skippingWeights(istream& in) {
  return in.iword(shapesOnlyIndex()) != 0;
}

static void readFloats(istream& in, size_t numFloats, bool binaryFloats, const string& name, vector<float>& buf) {
  const bool skip = skippingWeights(in);
  if(skip)
    buf.clear();
  else
    buf.resize(numFloats);
  if(!binaryFloats) {
    string tmp;
    for(size_t i = 0; i<numFloats; i++) {
      const float f = readFloatFast(in,tmp);
      if(!skip)
        buf[i] = f;
    }
    if(in.fail())
      throw StringError(name + ": could not read float weights. Invalid model - perhaps you are trying to load a .bin.gz model as a .txt.gz model?");
  }
  else {
    //KataGo hacky model format - "@BIN@" followed by the expected number of 32 bit floats, in little-endian binary
    testAssert(sizeof(float) == 4);
    bool halfFloats = false;
    {
      string s;
      int numCharsBeforeAt = 0;
      while((char)in.get() != '@') {
        numCharsBeforeAt++;
        //Something is wrong, there should not be this much whitespace
        if(numCharsBeforeAt > 100 || in.fail()) {
          throw StringError(name + ": could not read float weights. Invalid model - perhaps you are trying to load a .txt.gz model as a .bin.gz model?");
        }
      }
      s += (char)in.get();
      s += (char)in.get();
      s += (char)in.get();
      s += (char)in.get();
      //Enclosure fork: "@BIN16@" is the same block in 16-bit floats (export_model_pytorch.py -float16), for the
      //WebAssembly build's size limit (games/enclosure/wasm).
      if(s == "BIN1") {
        s += (char)in.get();
        s += (char)in.get();
        if(s != "BIN16@")
          throw StringError(name + ": did not find expected header for binary float16 block");
        halfFloats = true;
      }
      else if(s != "BIN@")
        throw StringError(name + ": did not find expected header for binary float block");
    }
    if(skip) {
      const std::streamoff bytes = (std::streamoff)(numFloats * (halfFloats ? sizeof(uint16_t) : sizeof(float)));
      if(!in.seekg(bytes, std::ios::cur)) {  //a stream that cannot seek reads them through
        in.clear();
        in.ignore((std::streamsize)bytes);
      }
      if(in.fail())
        throw StringError(name + ": did not find the expected number of floats in binary float block");
      return;
    }
    if(halfFloats) {
      vector<uint16_t> halves(numFloats);
      in.read((char*)halves.data(), numFloats*sizeof(uint16_t));
      if(in.fail())
        throw StringError(name + ": did not find the expected number of floats in binary float16 block");
      for(size_t i = 0; i<numFloats; i++) {
        uint16_t h = halves[i];
#if BYTE_ORDER == BIG_ENDIAN
        h = (uint16_t)((h << 8) | (h >> 8));
#endif
        //IEEE half to float: sign, 5-bit exponent (bias 15), 10-bit mantissa; subnormal halves are flushed to zero below.
        const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
        const uint32_t exponent = (h >> 10) & 0x1F;
        const uint32_t mantissa = h & 0x3FF;
        uint32_t bits;
        if(exponent == 0)
          bits = sign;
        else if(exponent == 31)
          bits = sign | 0x7F800000 | (mantissa << 13);
        else
          bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
        std::memcpy(&buf[i], &bits, sizeof(float));
      }
    }
    else {
    float* data = buf.data();
    char* bytes = (char*)data;
    in.read(bytes, numFloats*sizeof(float));

    if(in.fail())
      throw StringError(name + ": did not find the expected number of floats in binary float block");

#if BYTE_ORDER == BIG_ENDIAN
    for(size_t i = 0; i<numFloats; i++) {
      //Reverse byte order for big endian
      std::swap(bytes[i*4 + 0], bytes[i*4 + 3]);
      std::swap(bytes[i*4 + 1], bytes[i*4 + 2]);
    }
#endif
    }
  }

  //Flush fp32 subnormals to zero. Some model files have such values, which is negligible for behavior
  //but CPU arithmetic on them is extremely slow.
  for(size_t i = 0; i<numFloats; i++) {
    CHECKFINITE(buf[i],name);
    if(std::fpclassify(buf[i]) == FP_SUBNORMAL)
      buf[i] = 0.0f;
  }
}

//-----------------------------------------------------------------------------

static void parseResidualBlockStack(
  std::istream& in,
  int modelVersion,
  bool binaryFloats,
  const std::string& name,
  int numBlocks,
  int trunkNumChannels,
  std::vector<std::pair<int, unique_ptr_void>>& blocks
);


//-----------------------------------------------------------------------------

ConvLayerDesc::ConvLayerDesc()
  : convYSize(0), convXSize(0), inChannels(0), outChannels(0), dilationY(1), dilationX(1) {}

ConvLayerDesc::ConvLayerDesc(istream& in, bool binaryFloats) {
  in >> name;
  in >> convYSize;
  in >> convXSize;
  in >> inChannels;
  in >> outChannels;
  in >> dilationY;
  in >> dilationX;

  if(in.fail())
    throw StringError(name + ": convlayer failed to parse sizes and channels and dilations");

  if(convXSize <= 0 || convYSize <= 0)
    throw StringError(name + ": convolution filter sizes must be positive");
  if(inChannels <= 0 || outChannels <= 0)
    throw StringError(name + ": number of in and out channels must be positive");
  if(dilationX <= 0 || dilationY <= 0)
    throw StringError(name + ": dilation factors must be positive");
  if(convXSize % 2 != 1 || convYSize % 2 != 1)
    throw StringError(name + ": convolution filter sizes must be odd, found even sizes");

  // Model file order is y,x,ic,oc
  // Cuda's order is oc,ic,y,x
  int numWeights = convYSize * convXSize * inChannels * outChannels;
  int ocStride = convYSize * convXSize * inChannels;
  int icStride = convYSize * convXSize;
  int yStride = convXSize;
  int xStride = 1;

  vector<float> floats;
  readFloats(in, (size_t)convYSize * convXSize * inChannels * outChannels, binaryFloats, name, floats);
  if(skippingWeights(in))  //Enclosure fork: shapes only
    return;
  weights.resize(numWeights);
  size_t idx = 0;
  for(int y = 0; y < convYSize; y++) {
    for(int x = 0; x < convXSize; x++) {
      for(int ic = 0; ic < inChannels; ic++) {
        for(int oc = 0; oc < outChannels; oc++) {
          float w = floats[idx++];
          weights[oc * ocStride + ic * icStride + y * yStride + x * xStride] = w;
        }
      }
    }
  }
  if(in.fail())
    throw StringError(name + ": convlayer failed to expected number of float weights");
}

ConvLayerDesc::ConvLayerDesc(ConvLayerDesc&& other) {
  *this = std::move(other);
}

ConvLayerDesc& ConvLayerDesc::operator=(ConvLayerDesc&& other) {
  name = std::move(other.name);
  convYSize = other.convYSize;
  convXSize = other.convXSize;
  inChannels = other.inChannels;
  outChannels = other.outChannels;
  dilationY = other.dilationY;
  dilationX = other.dilationX;
  weights = std::move(other.weights);
  return *this;
}

double ConvLayerDesc::getSpatialConvDepth() const {
  // 1x1 = 0
  // 3x3 = 1
  // 5x5 = 2
  // ...
  return (convYSize + convXSize - 2) / 4.0;
}

int64_t ConvLayerDesc::getNumParameters() const {
  return (int64_t)weights.size();
}

void ConvLayerDesc::scaleOutputChannels(const std::vector<float>& scaling) {
  testAssert(weights.size() == convYSize * convXSize * inChannels * outChannels);
  testAssert(scaling.size() == outChannels);
  size_t idx = 0;
  for(int oc = 0; oc < outChannels; oc++) {
    for(int ic = 0; ic < inChannels; ic++) {
      for(int y = 0; y < convYSize; y++) {
        for(int x = 0; x < convXSize; x++) {
          weights[idx++] *= scaling[oc];
        }
      }
    }
  }
}

void ConvLayerDesc::releaseWeights() {
  std::vector<float>().swap(weights);
}

//-----------------------------------------------------------------------------

BatchNormLayerDesc::BatchNormLayerDesc() : numChannels(0), epsilon(0.001f), hasScale(false), hasBias(false) {}

BatchNormLayerDesc::BatchNormLayerDesc(istream& in, bool binaryFloats) {
  in >> name;
  in >> numChannels;
  in >> epsilon;
  in >> hasScale;
  in >> hasBias;

  if(in.fail())
    throw StringError(name + ": bnlayer failed to parse num channels and epsilon and hasScale and hasBias");

  if(numChannels < 1)
    throw StringError(name + ": numChannels (" + Global::intToString(numChannels) + ") < 1");
  if(!(epsilon > 0) || !isfinite(epsilon))
    throw StringError(name + ": epsilon (" + Global::floatToString(epsilon) + ") is not positive and finite");

  vector<float> floats;
  readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
  mean = floats;
  readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
  variance = floats;

  if(hasScale) {
    readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
    scale = floats;
  }
  else {
    scale.resize(numChannels);
    for(int c = 0; c < numChannels; c++)
      scale[c] = 1.0;
  }

  if(hasBias) {
    readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
    bias = floats;
  }
  else {
    bias.resize(numChannels);
    for(int c = 0; c < numChannels; c++)
      bias[c] = 0.0;
  }

  if(in.fail())
    throw StringError(
      name + ": bnlayer failed to parse expected number of batch norm mean, variance, bias, scale values");

  if(!skippingWeights(in))  //Enclosure fork: shapes only
    computeMerged();
}

BatchNormLayerDesc::BatchNormLayerDesc(BatchNormLayerDesc&& other) {
  *this = std::move(other);
}

BatchNormLayerDesc& BatchNormLayerDesc::operator=(BatchNormLayerDesc&& other) {
  name = std::move(other.name);
  numChannels = other.numChannels;
  epsilon = other.epsilon;
  hasScale = other.hasScale;
  hasBias = other.hasBias;
  mean = std::move(other.mean);
  variance = std::move(other.variance);
  scale = std::move(other.scale);
  bias = std::move(other.bias);
  mergedScale = std::move(other.mergedScale);
  mergedBias = std::move(other.mergedBias);
  return *this;
}


int64_t BatchNormLayerDesc::getNumParameters() const {
  // Count the learnable scale and bias (gamma/beta); mean and variance are running
  // statistics rather than learned parameters.
  return (int64_t)(hasScale ? numChannels : 0) + (int64_t)(hasBias ? numChannels : 0);
}

void BatchNormLayerDesc::computeMerged() {
  mergedScale.resize(numChannels);
  mergedBias.resize(numChannels);
  for(int c = 0; c < numChannels; c++) {
    mergedScale[c] = scale[c] / sqrt(variance[c] + epsilon);
    mergedBias[c] = bias[c] - mergedScale[c] * mean[c];
  }
}

void BatchNormLayerDesc::scaleInputChannels(const std::vector<float>& scaling) {
  testAssert(mergedScale.size() == numChannels);
  testAssert(scaling.size() == numChannels);
  epsilon = (float)(1e-20);
  for(int c = 0; c < numChannels; c++) {
    mergedScale[c] *= scaling[c];

    mean[c] = 0.0f;
    variance[c] = 1.0f - epsilon;
    scale[c] = mergedScale[c];
    bias[c] = mergedBias[c];
  }
}

// Purpose of this is to grab any factors that downscale the values, and instead of applying
// them at this layer, return those values so they can be folded in to a different layer.
void BatchNormLayerDesc::extractChannelFactorsAbsLtOne(std::vector<float>& channelFactors) {
  epsilon = (float)(1e-20);

  channelFactors = std::vector<float>(numChannels);
  for(int i = 0; i < numChannels; i++) {
    if(abs(mergedScale[i]) < 1.0f) {
      channelFactors[i] = mergedScale[i];
      mergedScale[i] = 1.0f;
    }
    else {
      channelFactors[i] = 1.0f;
    }

    mean[i] = 0.0f;
    variance[i] = 1.0f - epsilon;
    scale[i] = mergedScale[i];
    bias[i] = mergedBias[i];
  }
}
void BatchNormLayerDesc::extractChannelFactorsAbsLtOneWithInverses(std::vector<float>& channelFactors, std::vector<float>& invChannelFactors) {
  epsilon = (float)(1e-20);

  channelFactors = std::vector<float>(numChannels);
  invChannelFactors = std::vector<float>(numChannels);
  for(int i = 0; i < numChannels; i++) {
    // Much more gentle, since if we want the inverse channels, then there might be places that still upscale.
    if(abs(mergedScale[i]) < 1.0f / 2.0f) {
      channelFactors[i] = 1.0f / 2.0f;
      invChannelFactors[i] = 2.0f;
      mergedScale[i] *= 2.0f;
    }
    else if(abs(mergedScale[i]) < 1.0f) {
      channelFactors[i] = mergedScale[i];
      invChannelFactors[i] = 1.0f / mergedScale[i];
      mergedScale[i] = 1.0f;
    }
    else {
      channelFactors[i] = 1.0f;
      invChannelFactors[i] = 1.0f;
    }

    mean[i] = 0.0f;
    variance[i] = 1.0f - epsilon;
    scale[i] = mergedScale[i];
    bias[i] = mergedBias[i];
  }
}

void BatchNormLayerDesc::applyScale8ToReduceActivations() {
  epsilon = (float)(1e-20);

  for(int c = 0; c < numChannels; c++) {
    mergedBias[c] *= 0.125f;

    mean[c] = 0.0f;
    variance[c] = 1.0f - epsilon;
    scale[c] = mergedScale[c];
    bias[c] = mergedBias[c];
  }
}

void BatchNormLayerDesc::releaseWeights() {
  std::vector<float>().swap(mean);
  std::vector<float>().swap(variance);
  std::vector<float>().swap(scale);
  std::vector<float>().swap(bias);
  std::vector<float>().swap(mergedScale);
  std::vector<float>().swap(mergedBias);
}


//-----------------------------------------------------------------------------

ActivationLayerDesc::ActivationLayerDesc() : name(), activation(ACTIVATION_RELU) {}

ActivationLayerDesc::ActivationLayerDesc(istream& in, int modelVersion) {
  in >> name;
  if(modelVersion >= 11) {
    string kind;
    in >> kind;
    if(kind == "ACTIVATION_IDENTITY")
      activation = ACTIVATION_IDENTITY;
    else if(kind == "ACTIVATION_RELU")
      activation = ACTIVATION_RELU;
    else if(kind == "ACTIVATION_MISH")
      activation = ACTIVATION_MISH;
    else if(kind == "ACTIVATION_SILU")
      activation = ACTIVATION_SILU;
    else
      throw StringError(
        name + ": unknown activation " + kind
      );
  }
  else {
    activation = ACTIVATION_RELU;
  }
}

ActivationLayerDesc::ActivationLayerDesc(ActivationLayerDesc&& other) {
  *this = std::move(other);
}

ActivationLayerDesc& ActivationLayerDesc::operator=(ActivationLayerDesc&& other) {
  name = std::move(other.name);
  activation = other.activation;
  return *this;
}

// Scale 8 means that all activations in the relevant part of the net are divided by 8
// and we adapt all functions so that the computations we do are equivalent in this space.
// In particular, since we are transforming any input activation x => x/8, if the output
// of a layer was f(x) before, it now needs to be f(x)/8.
// Therefore, we need an activation function g s.t. g(x/8) => f(x)/8, or equivalently
// g(x) = f(8x)/8
void ActivationLayerDesc::applyScale8ToReduceActivations() {
  if(activation == ACTIVATION_IDENTITY) {
    // pass. If f(x) = x, then g(x) = f(8x)/8 = 8x/8 = x = f(x)
  }
  else if(activation == ACTIVATION_RELU) {
    // pass. If f(x) = max(x,0), then g(x) = f(8x)/8 = max(8x,0)/8 = max(x,0) = f(x)
  }
  else if(activation == ACTIVATION_MISH) {
    // If f(x) = x * tanh(softplus(x)) then g(x) = f(8x)/8 = 8x * tanh(softplus(8x)) / 8 = x * tanh(softplus(8x))
    // So we need a new activation function "mish_scale8" which we define as mish_scale8(x) = x * tanh(softplus(8x))
    activation = ACTIVATION_MISH_SCALE8;
  }
  else if(activation == ACTIVATION_SILU) {
    // Not implemented right now, but if we wanted to, it would be:
    // If f(x) = x / (1+exp(-x)) then g(x) = f(8x)/8 = 8x / (1+exp(-8x)) / 8 = x / (1+exp(-8x))
    // So we need a new activation function "silu_scale8" which we define as silu_scale8(x) = x / (1+exp(-8x))
    throw StringError("applyScale8ToReduceActivations not supported for ACTIVATION_SILU");
  }
  else if(activation == ACTIVATION_MISH_SCALE8) {
    throw StringError("Cannot applyScale8ToReduceActivations twice, already applied");
  }
  else {
    ASSERT_UNREACHABLE;
  }
}

//-----------------------------------------------------------------------------

MatMulLayerDesc::MatMulLayerDesc() : name(), inChannels(0), outChannels(0), weights() {}

MatMulLayerDesc::MatMulLayerDesc(istream& in, bool binaryFloats) {
  in >> name;
  in >> inChannels;
  in >> outChannels;

  if(in.fail())
    throw StringError(name + ": matmullayer failed to parse num channels");
  if(inChannels <= 0 || outChannels <= 0)
    throw StringError(name + ": number of in and out channels must be positive");

  // Model file order is ic,oc
  // Cublas order used is also ic,oc since we transpose
  int numWeights = inChannels * outChannels;
  int icStride = outChannels;
  int ocStride = 1;

  vector<float> floats;
  readFloats(in, (size_t)inChannels * outChannels, binaryFloats, name, floats);
  if(skippingWeights(in))  //Enclosure fork: shapes only
    return;
  weights.resize(numWeights);
  size_t idx = 0;
  for(int ic = 0; ic < inChannels; ic++) {
    for(int oc = 0; oc < outChannels; oc++) {
      float w = floats[idx++];
      weights[oc * ocStride + ic * icStride] = w;
    }
  }
  if(in.fail())
    throw StringError(name + ": matmullayer failed to parse expected number of matmul weights");
}

MatMulLayerDesc::MatMulLayerDesc(MatMulLayerDesc&& other) {
  *this = std::move(other);
}

MatMulLayerDesc& MatMulLayerDesc::operator=(MatMulLayerDesc&& other) {
  name = std::move(other.name);
  inChannels = other.inChannels;
  outChannels = other.outChannels;
  weights = std::move(other.weights);
  return *this;
}


int64_t MatMulLayerDesc::getNumParameters() const {
  return (int64_t)weights.size();
}

void MatMulLayerDesc::scaleOutputChannels(const std::vector<float>& scaling) {
  testAssert(weights.size() == inChannels * outChannels);
  testAssert(scaling.size() == outChannels);
  size_t idx = 0;
  for(int ic = 0; ic < inChannels; ic++) {
    for(int oc = 0; oc < outChannels; oc++) {
      weights[idx++] *= scaling[oc];
    }
  }
}

void MatMulLayerDesc::releaseWeights() {
  std::vector<float>().swap(weights);
}


//-----------------------------------------------------------------------------

MatBiasLayerDesc::MatBiasLayerDesc() : name(), numChannels(0), weights() {}

MatBiasLayerDesc::MatBiasLayerDesc(istream& in, bool binaryFloats) {
  in >> name;
  in >> numChannels;

  if(in.fail())
    throw StringError(name + ": matbiaslayer failed to parse num channels");
  if(numChannels <= 0)
    throw StringError(name + ": number of channels must be positive");

  weights.resize(numChannels);

  vector<float> floats;
  readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
  weights = floats;

  if(in.fail())
    throw StringError(name + ": matbiaslayer failed to parse expected number of matbias weights");
}

MatBiasLayerDesc::MatBiasLayerDesc(MatBiasLayerDesc&& other) {
  *this = std::move(other);
}

MatBiasLayerDesc& MatBiasLayerDesc::operator=(MatBiasLayerDesc&& other) {
  name = std::move(other.name);
  numChannels = other.numChannels;
  weights = std::move(other.weights);
  return *this;
}

int64_t MatBiasLayerDesc::getNumParameters() const {
  return (int64_t)weights.size();
}

void MatBiasLayerDesc::applyScale8ToReduceActivations() {
  for(int c = 0; c < numChannels; c++) {
    weights[c] *= 0.125f;
  }
}

void MatBiasLayerDesc::releaseWeights() {
  std::vector<float>().swap(weights);
}

//-----------------------------------------------------------------------------

ResidualBlockDesc::ResidualBlockDesc() {}

ResidualBlockDesc::ResidualBlockDesc(istream& in, int modelVersion, bool binaryFloats) {
  in >> name;
  if(in.fail())
    throw StringError(name + ": res block failed to parse name");

  preBN = BatchNormLayerDesc(in,binaryFloats);
  preActivation = ActivationLayerDesc(in,modelVersion);
  regularConv = ConvLayerDesc(in,binaryFloats);
  midBN = BatchNormLayerDesc(in,binaryFloats);
  midActivation = ActivationLayerDesc(in,modelVersion);
  finalConv = ConvLayerDesc(in,binaryFloats);

  if(preBN.numChannels != regularConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": preBN.numChannels (%d) != regularConv.inChannels (%d)", preBN.numChannels, regularConv.inChannels));
  if(midBN.numChannels != regularConv.outChannels)
    throw StringError(
      name + Global::strprintf(
               ": midBN.numChannels (%d) != regularConv.outChannels (%d)", midBN.numChannels, regularConv.outChannels));
  if(midBN.numChannels != finalConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": midBN.numChannels (%d) != finalConv.inChannels (%d)", midBN.numChannels, finalConv.inChannels));

  if(in.fail())
    throw StringError(name + ": res block parse failure (istream fail() return true)");
}

ResidualBlockDesc::ResidualBlockDesc(ResidualBlockDesc&& other) {
  *this = std::move(other);
}

ResidualBlockDesc& ResidualBlockDesc::operator=(ResidualBlockDesc&& other) {
  name = std::move(other.name);
  preBN = std::move(other.preBN);
  preActivation = std::move(other.preActivation);
  regularConv = std::move(other.regularConv);
  midBN = std::move(other.midBN);
  midActivation = std::move(other.midActivation);
  finalConv = std::move(other.finalConv);
  return *this;
}

void ResidualBlockDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(regularConv);
  f(finalConv);
}

double ResidualBlockDesc::getSpatialConvDepth() const {
  return regularConv.getSpatialConvDepth() + finalConv.getSpatialConvDepth();
}

int64_t ResidualBlockDesc::getNumParameters() const {
  return
    preBN.getNumParameters() +
    regularConv.getNumParameters() +
    midBN.getNumParameters() +
    finalConv.getNumParameters();
}

void ResidualBlockDesc::transformToReduceActivations() {
  // Merge in any multiplications by values less than 1.0 to happen earlier.
  std::vector<float> channelFactors;
  midBN.extractChannelFactorsAbsLtOne(channelFactors);
  regularConv.scaleOutputChannels(channelFactors);
}

void ResidualBlockDesc::applyScale8ToReduceActivations() {
  preBN.applyScale8ToReduceActivations();
  preActivation.applyScale8ToReduceActivations();
  midBN.applyScale8ToReduceActivations();
  midActivation.applyScale8ToReduceActivations();
}

void ResidualBlockDesc::releaseWeights() {
  preBN.releaseWeights();
  regularConv.releaseWeights();
  midBN.releaseWeights();
  finalConv.releaseWeights();
}

//-----------------------------------------------------------------------------

GlobalPoolingResidualBlockDesc::GlobalPoolingResidualBlockDesc() {}

GlobalPoolingResidualBlockDesc::GlobalPoolingResidualBlockDesc(istream& in, int vrsn, bool binaryFloats) {
  in >> name;
  if(in.fail())
    throw StringError(name + ": gpool res block failed to parse name");
  modelVersion = vrsn;
  preBN = BatchNormLayerDesc(in,binaryFloats);
  preActivation = ActivationLayerDesc(in,modelVersion);
  regularConv = ConvLayerDesc(in,binaryFloats);
  gpoolConv = ConvLayerDesc(in,binaryFloats);
  gpoolBN = BatchNormLayerDesc(in,binaryFloats);
  gpoolActivation = ActivationLayerDesc(in,modelVersion);
  gpoolToBiasMul = MatMulLayerDesc(in,binaryFloats);
  midBN = BatchNormLayerDesc(in,binaryFloats);
  midActivation = ActivationLayerDesc(in,modelVersion);
  finalConv = ConvLayerDesc(in,binaryFloats);

  if(preBN.numChannels != regularConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": preBN.numChannels (%d) != regularConv.inChannels (%d)", preBN.numChannels, regularConv.inChannels));
  if(preBN.numChannels != gpoolConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": preBN.numChannels (%d) != gpoolConv.inChannels (%d)", preBN.numChannels, gpoolConv.inChannels));
  if(gpoolBN.numChannels != gpoolConv.outChannels)
    throw StringError(
      name + Global::strprintf(
               ": gpoolBN.numChannels (%d) != gpoolConv.outChannels (%d)", gpoolBN.numChannels, gpoolConv.outChannels));
  if(gpoolBN.numChannels * 3 != gpoolToBiasMul.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": gpoolBN.numChannels * 3 (%d) != gpoolToBiasMul.inChannels (%d)",
               gpoolBN.numChannels * 3,
               gpoolToBiasMul.inChannels));
  if(midBN.numChannels != regularConv.outChannels)
    throw StringError(
      name + Global::strprintf(
               ": midBN.numChannels (%d) != regularConv.outChannels (%d)", midBN.numChannels, regularConv.outChannels));
  if(midBN.numChannels != gpoolToBiasMul.outChannels)
    throw StringError(
      name +
      Global::strprintf(
        ": midBN.numChannels (%d) != gpoolToBiasMul.outChannels (%d)", midBN.numChannels, gpoolToBiasMul.outChannels));
  if(midBN.numChannels != finalConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": midBN.numChannels (%d) != finalConv.inChannels (%d)", midBN.numChannels, finalConv.inChannels));

  if(in.fail())
    throw StringError(name + ": gpool res block parse failure (istream fail() return true)");
}

GlobalPoolingResidualBlockDesc::GlobalPoolingResidualBlockDesc(GlobalPoolingResidualBlockDesc&& other) {
  *this = std::move(other);
}

GlobalPoolingResidualBlockDesc& GlobalPoolingResidualBlockDesc::operator=(GlobalPoolingResidualBlockDesc&& other) {
  name = std::move(other.name);
  preBN = std::move(other.preBN);
  preActivation = std::move(other.preActivation);
  regularConv = std::move(other.regularConv);
  gpoolConv = std::move(other.gpoolConv);
  gpoolBN = std::move(other.gpoolBN);
  gpoolActivation = std::move(other.gpoolActivation);
  gpoolToBiasMul = std::move(other.gpoolToBiasMul);
  midBN = std::move(other.midBN);
  midActivation = std::move(other.midActivation);
  finalConv = std::move(other.finalConv);
  return *this;
}

void GlobalPoolingResidualBlockDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(regularConv);
  f(gpoolConv);
  f(finalConv);
}

double GlobalPoolingResidualBlockDesc::getSpatialConvDepth() const {
  return regularConv.getSpatialConvDepth() + finalConv.getSpatialConvDepth();
}

int64_t GlobalPoolingResidualBlockDesc::getNumParameters() const {
  return
    preBN.getNumParameters() +
    regularConv.getNumParameters() +
    gpoolConv.getNumParameters() +
    gpoolBN.getNumParameters() +
    gpoolToBiasMul.getNumParameters() +
    midBN.getNumParameters() +
    finalConv.getNumParameters();
}


void GlobalPoolingResidualBlockDesc::transformToReduceActivations() {
  // Merge in any multiplications by values less than 1.0 to happen earlier.
  {
    std::vector<float> channelFactors;
    midBN.extractChannelFactorsAbsLtOne(channelFactors);
    regularConv.scaleOutputChannels(channelFactors);
    gpoolToBiasMul.scaleOutputChannels(channelFactors);
  }
  {
    std::vector<float> channelFactors;
    gpoolBN.extractChannelFactorsAbsLtOne(channelFactors);
    gpoolConv.scaleOutputChannels(channelFactors);
  }
}

void GlobalPoolingResidualBlockDesc::applyScale8ToReduceActivations() {
  preBN.applyScale8ToReduceActivations();
  preActivation.applyScale8ToReduceActivations();
  gpoolBN.applyScale8ToReduceActivations();
  gpoolActivation.applyScale8ToReduceActivations();
  midBN.applyScale8ToReduceActivations();
  midActivation.applyScale8ToReduceActivations();
}

void GlobalPoolingResidualBlockDesc::releaseWeights() {
  preBN.releaseWeights();
  regularConv.releaseWeights();
  gpoolConv.releaseWeights();
  gpoolBN.releaseWeights();
  gpoolToBiasMul.releaseWeights();
  midBN.releaseWeights();
  finalConv.releaseWeights();
}

//-----------------------------------------------------------------------------

NestedBottleneckResidualBlockDesc::NestedBottleneckResidualBlockDesc() {}

NestedBottleneckResidualBlockDesc::NestedBottleneckResidualBlockDesc(istream& in, int modelVersion, bool binaryFloats) {
  in >> name;
  if(in.fail())
    throw StringError(name + ": res block failed to parse name");
  in >> numBlocks;
  if(in.fail())
    throw StringError(name + ": nested bottleneck res block failed to parse num blocks");
  if(numBlocks < 1)
    throw StringError(name + ": nested bottleneck res block num blocks must be positive");

  preBN = BatchNormLayerDesc(in,binaryFloats);
  preActivation = ActivationLayerDesc(in,modelVersion);
  preConv = ConvLayerDesc(in,binaryFloats);

  parseResidualBlockStack(in, modelVersion, binaryFloats, name, numBlocks, preConv.outChannels, blocks);
  //KataGame fork (2026-11-03, abscls-ra93.3): the patch block is a block of the trunk only.
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == PATCH_TRANSFORMER_BLOCK_KIND)
      throw StringError(name + ": a nested bottleneck block cannot hold a patch transformer block");
  }

  postBN = BatchNormLayerDesc(in,binaryFloats);
  postActivation = ActivationLayerDesc(in,modelVersion);
  postConv = ConvLayerDesc(in,binaryFloats);

  if(preBN.numChannels != preConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": preBN.numChannels (%d) != preConv.inChannels (%d)", preBN.numChannels, preConv.inChannels));
  if(postBN.numChannels != preConv.outChannels)
    throw StringError(
      name + Global::strprintf(
               ": postBN.numChannels (%d) != preConv.outChannels (%d)", postBN.numChannels, preConv.outChannels));
  if(postBN.numChannels != postConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": postBN.numChannels (%d) != postConv.inChannels (%d)", postBN.numChannels, postConv.inChannels));

  if(in.fail())
    throw StringError(name + ": nested res block parse failure (istream fail() return true)");
}

NestedBottleneckResidualBlockDesc::NestedBottleneckResidualBlockDesc(NestedBottleneckResidualBlockDesc&& other) {
  *this = std::move(other);
}

NestedBottleneckResidualBlockDesc& NestedBottleneckResidualBlockDesc::operator=(NestedBottleneckResidualBlockDesc&& other) {
  name = std::move(other.name);
  numBlocks = other.numBlocks;
  preBN = std::move(other.preBN);
  preActivation = std::move(other.preActivation);
  preConv = std::move(other.preConv);
  blocks = std::move(other.blocks);
  postBN = std::move(other.postBN);
  postActivation = std::move(other.postActivation);
  postConv = std::move(other.postConv);
  return *this;
}

void NestedBottleneckResidualBlockDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(preConv);
  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      const ResidualBlockDesc* desc = (const ResidualBlockDesc*)blocks[i].second.get();
      desc->iterConvLayers(f);
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      const GlobalPoolingResidualBlockDesc* desc = (const GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->iterConvLayers(f);
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc* desc = (const NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->iterConvLayers(f);
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      // No conv layers in transformer attention blocks
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      // No conv layers in transformer FFN blocks
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  f(postConv);
}

double NestedBottleneckResidualBlockDesc::getSpatialConvDepth() const {
  double depth = 0;
  depth += preConv.getSpatialConvDepth();

  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      const ResidualBlockDesc* desc = (const ResidualBlockDesc*)blocks[i].second.get();
      depth += desc->getSpatialConvDepth();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      const GlobalPoolingResidualBlockDesc* desc = (const GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      depth += desc->getSpatialConvDepth();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc* desc = (const NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      depth += desc->getSpatialConvDepth();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      // Transformer blocks don't technically contribute spatial conv depth but in practice
      // we count it as 2 for things that want to get a crude idea of model size.
      depth += 2;
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      // Transformer blocks don't technically contribute spatial conv depth but in practice
      // we count it as 2 for things that want to get a crude idea of model size.
      depth += 2;
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  depth += postConv.getSpatialConvDepth();
  return depth;
}

int64_t NestedBottleneckResidualBlockDesc::getNumParameters() const {
  int64_t numParameters = 0;
  numParameters += preBN.getNumParameters();
  numParameters += preConv.getNumParameters();

  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      const ResidualBlockDesc* desc = (const ResidualBlockDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      const GlobalPoolingResidualBlockDesc* desc = (const GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc* desc = (const NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      const TransformerAttentionDesc* desc = (const TransformerAttentionDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      const TransformerFFNDesc* desc = (const TransformerFFNDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  numParameters += postBN.getNumParameters();
  numParameters += postConv.getNumParameters();
  return numParameters;
}

static bool blocksContainTransformer(const std::vector<std::pair<int, unique_ptr_void>>& blocks) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(isTransformerBlockKind(blocks[i].first))  //KataGame fork (2026-11-03): the patch block too (desc.h)
      return true;
  }
  return false;
}

void NestedBottleneckResidualBlockDesc::transformToReduceActivations() {
  // Extract per-channel scale factors from postBN and push into adjacent layers.
  // Skip the per-channel scaling if any immediate child is a transformer block
  // (RMSNorm is not invariant to per-channel scaling). But still recurse into
  // child blocks for their own internal optimizations.
  bool hasTransformerChild = blocksContainTransformer(blocks);

  if(!hasTransformerChild) {
    std::vector<float> channelFactors;
    std::vector<float> invChannelFactors;
    postBN.extractChannelFactorsAbsLtOneWithInverses(channelFactors,invChannelFactors);
    preConv.scaleOutputChannels(channelFactors);

    for(size_t i = 0; i < blocks.size(); i++) {
      if(blocks[i].first == ORDINARY_BLOCK_KIND) {
        ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
        desc->preBN.scaleInputChannels(invChannelFactors);
        desc->finalConv.scaleOutputChannels(channelFactors);
      }
      else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
        GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
        desc->preBN.scaleInputChannels(invChannelFactors);
        desc->finalConv.scaleOutputChannels(channelFactors);
      }
      else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
        NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
        desc->preBN.scaleInputChannels(invChannelFactors);
        desc->postConv.scaleOutputChannels(channelFactors);
      }
      else {
        ASSERT_UNREACHABLE;
      }
    }
  }

  // Recurse into child blocks for their own internal optimizations
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
      desc->transformToReduceActivations();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->transformToReduceActivations();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->transformToReduceActivations();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND ||
            blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      // No internal optimization needed for transformer blocks
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

void NestedBottleneckResidualBlockDesc::applyScale8ToReduceActivations() {
  preBN.applyScale8ToReduceActivations();
  preActivation.applyScale8ToReduceActivations();

  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
      desc->applyScale8ToReduceActivations();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->applyScale8ToReduceActivations();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->applyScale8ToReduceActivations();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND ||
            blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      // Should not be reached - ModelDesc::applyScale8 guards against models with transformers
      throw StringError("applyScale8ToReduceActivations called on block stack containing transformer blocks");
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  postBN.applyScale8ToReduceActivations();
  postActivation.applyScale8ToReduceActivations();
}

void NestedBottleneckResidualBlockDesc::releaseWeights() {
  preBN.releaseWeights();
  preConv.releaseWeights();
  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionDesc* desc = (TransformerAttentionDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNDesc* desc = (TransformerFFNDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  postBN.releaseWeights();
  postConv.releaseWeights();
}

//-----------------------------------------------------------------------------

RMSNormLayerDesc::RMSNormLayerDesc() : numChannels(0), epsilon(0), spatial(false), cgroupSize(0) {}

RMSNormLayerDesc::RMSNormLayerDesc(istream& in, bool binaryFloats) {
  in >> name;
  in >> numChannels;
  in >> epsilon;
  int spatialInt;
  in >> spatialInt;
  spatial = (spatialInt != 0);
  in >> cgroupSize;

  if(in.fail())
    throw StringError(name + ": rmsnorm layer failed to parse parameters");
  if(!(epsilon > 0) || epsilon > 1.0f)
    throw StringError(name + ": rmsnorm epsilon (" + Global::doubleToString(epsilon) + ") is not positive or is too large");
  if(numChannels < 1)
    throw StringError(name + ": rmsnorm numChannels (" + Global::intToString(numChannels) + ") < 1");
  if(cgroupSize != 0)
    throw StringError(name + ": rmsnorm cgroupSize (" + Global::intToString(cgroupSize) + ") != 0, grouped spatial RMSNorm is not supported");

  vector<float> floats;
  readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
  gamma = floats;
  readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
  beta = floats;

  if(in.fail())
    throw StringError(name + ": rmsnorm layer failed to parse gamma/beta weights");
}

RMSNormLayerDesc::RMSNormLayerDesc(RMSNormLayerDesc&& other) {
  *this = std::move(other);
}

RMSNormLayerDesc& RMSNormLayerDesc::operator=(RMSNormLayerDesc&& other) {
  name = std::move(other.name);
  numChannels = other.numChannels;
  epsilon = other.epsilon;
  spatial = other.spatial;
  cgroupSize = other.cgroupSize;
  gamma = std::move(other.gamma);
  beta = std::move(other.beta);
  return *this;
}

int64_t RMSNormLayerDesc::getNumParameters() const {
  return (int64_t)gamma.size() + (int64_t)beta.size();
}

void RMSNormLayerDesc::releaseWeights() {
  std::vector<float>().swap(gamma);
  std::vector<float>().swap(beta);
}

//-----------------------------------------------------------------------------

TransformerRMSNormDesc::TransformerRMSNormDesc() : numChannels(0), epsilon(0) {}

TransformerRMSNormDesc::TransformerRMSNormDesc(istream& in, bool binaryFloats) {
  in >> name;
  in >> numChannels;
  in >> epsilon;

  if(in.fail())
    throw StringError(name + ": transformer rmsnorm failed to parse parameters");
  if(numChannels < 1)
    throw StringError(name + ": transformer rmsnorm numChannels (" + Global::intToString(numChannels) + ") < 1");
  if(!(epsilon > 0) || epsilon > 1.0f)
    throw StringError(name + ": transformer rmsnorm epsilon (" + Global::doubleToString(epsilon) + ") is not positive or is too large");

  vector<float> floats;
  readFloats(in, (size_t)numChannels, binaryFloats, name, floats);
  weight = floats;

  if(in.fail())
    throw StringError(name + ": transformer rmsnorm failed to parse weights");
}

TransformerRMSNormDesc::TransformerRMSNormDesc(TransformerRMSNormDesc&& other) {
  *this = std::move(other);
}

TransformerRMSNormDesc& TransformerRMSNormDesc::operator=(TransformerRMSNormDesc&& other) {
  name = std::move(other.name);
  numChannels = other.numChannels;
  epsilon = other.epsilon;
  weight = std::move(other.weight);
  return *this;
}

int64_t TransformerRMSNormDesc::getNumParameters() const {
  return (int64_t)weight.size();
}

void TransformerRMSNormDesc::releaseWeights() {
  std::vector<float>().swap(weight);
}

//-----------------------------------------------------------------------------

TransformerAttentionDesc::TransformerAttentionDesc()
  : numHeads(0), numKVHeads(0), qHeadDim(0), vHeadDim(0),
    useRope(false), learnableRope(false),
    ropeNumKVHeads(0), ropeNumPairs(0), ropeTheta(0.0f)
{}

TransformerAttentionDesc::TransformerAttentionDesc(istream& in, bool binaryFloats) {
  in >> name;
  if(in.fail())
    throw StringError(name + ": transformer attention block failed to parse name");

  in >> numHeads;
  in >> numKVHeads;
  in >> qHeadDim;
  in >> vHeadDim;
  int useRopeInt, learnableRopeInt;
  in >> useRopeInt;
  in >> learnableRopeInt;
  useRope = (useRopeInt != 0);
  learnableRope = (learnableRopeInt != 0);

  if(in.fail())
    throw StringError(name + ": transformer attention block failed to parse header");
  if(numHeads < 1 || numKVHeads < 1)
    throw StringError(name + ": transformer attention numHeads and numKVHeads must be positive");
  if(numHeads % numKVHeads != 0)
    throw StringError(name + ": numHeads must be divisible by numKVHeads");
  if(qHeadDim < 1 || vHeadDim < 1)
    throw StringError(name + ": head dims must be positive");
  // RoPE rotates interleaved channel pairs (2p, 2p+1), so qHeadDim must be even when rope is used.
  // All backends assume this (qHeadDim/2 pairs); guard here so an odd qHeadDim fails loudly at load
  // rather than silently dropping the last channel.
  if(useRope && qHeadDim % 2 != 0)
    throw StringError(name + Global::strprintf(": qHeadDim (%d) must be even when RoPE is used", qHeadDim));

  preLN = TransformerRMSNormDesc(in, binaryFloats);
  qProj = MatMulLayerDesc(in, binaryFloats);
  kProj = MatMulLayerDesc(in, binaryFloats);
  vProj = MatMulLayerDesc(in, binaryFloats);
  outProj = MatMulLayerDesc(in, binaryFloats);

  if(qProj.outChannels != numHeads * qHeadDim)
    throw StringError(name + Global::strprintf(": qProj.outChannels (%d) != numHeads*qHeadDim (%d)", qProj.outChannels, numHeads * qHeadDim));
  if(kProj.outChannels != numKVHeads * qHeadDim)
    throw StringError(name + Global::strprintf(": kProj.outChannels (%d) != numKVHeads*qHeadDim (%d)", kProj.outChannels, numKVHeads * qHeadDim));
  if(vProj.outChannels != numKVHeads * vHeadDim)
    throw StringError(name + Global::strprintf(": vProj.outChannels (%d) != numKVHeads*vHeadDim (%d)", vProj.outChannels, numKVHeads * vHeadDim));
  if(outProj.inChannels != numHeads * vHeadDim)
    throw StringError(name + Global::strprintf(": outProj.inChannels (%d) != numHeads*vHeadDim (%d)", outProj.inChannels, numHeads * vHeadDim));

  ropeNumKVHeads = 0;
  ropeNumPairs = 0;
  ropeTheta = 0.0f;

  if(useRope) {
    if(learnableRope) {
      string ropeFreqsName;
      in >> ropeFreqsName;
      in >> ropeNumKVHeads;
      in >> ropeNumPairs;
      int ropeDim2;
      in >> ropeDim2;
      if(in.fail())
        throw StringError(name + ": failed to parse learnable rope freq header");
      if(ropeNumKVHeads != numKVHeads)
        throw StringError(name + Global::strprintf(": ropeNumKVHeads (%d) != numKVHeads (%d)", ropeNumKVHeads, numKVHeads));
      if(ropeNumPairs != qHeadDim / 2)
        throw StringError(name + Global::strprintf(": ropeNumPairs (%d) != qHeadDim/2 (%d)", ropeNumPairs, qHeadDim / 2));
      if(ropeDim2 != 2)
        throw StringError(name + ": rope freq dim2 must be 2");

      vector<float> floats;
      readFloats(in, (size_t)ropeNumKVHeads * ropeNumPairs * 2, binaryFloats, name, floats);
      ropeFreqs = floats;
    }
    else {
      string ropeThetaName;
      in >> ropeThetaName;
      in >> ropeTheta;
      if(in.fail())
        throw StringError(name + ": failed to parse rope theta");
      if(!(ropeTheta > 0.0f) || !isfinite(ropeTheta))
        throw StringError(name + ": rope theta must be positive and finite");
    }
  }

  if(in.fail())
    throw StringError(name + ": transformer attention block parse failure (istream fail() return true)");
}

TransformerAttentionDesc::TransformerAttentionDesc(TransformerAttentionDesc&& other) {
  *this = std::move(other);
}

TransformerAttentionDesc& TransformerAttentionDesc::operator=(TransformerAttentionDesc&& other) {
  name = std::move(other.name);
  numHeads = other.numHeads;
  numKVHeads = other.numKVHeads;
  qHeadDim = other.qHeadDim;
  vHeadDim = other.vHeadDim;
  useRope = other.useRope;
  learnableRope = other.learnableRope;
  preLN = std::move(other.preLN);
  qProj = std::move(other.qProj);
  kProj = std::move(other.kProj);
  vProj = std::move(other.vProj);
  outProj = std::move(other.outProj);
  ropeNumKVHeads = other.ropeNumKVHeads;
  ropeNumPairs = other.ropeNumPairs;
  ropeFreqs = std::move(other.ropeFreqs);
  ropeTheta = other.ropeTheta;
  return *this;
}

int64_t TransformerAttentionDesc::getNumParameters() const {
  return
    preLN.getNumParameters() +
    qProj.getNumParameters() +
    kProj.getNumParameters() +
    vProj.getNumParameters() +
    outProj.getNumParameters() +
    (int64_t)ropeFreqs.size();  // learnable RoPE frequencies, empty for fixed/no RoPE
}

void TransformerAttentionDesc::releaseWeights() {
  preLN.releaseWeights();
  qProj.releaseWeights();
  kProj.releaseWeights();
  vProj.releaseWeights();
  outProj.releaseWeights();
  std::vector<float>().swap(ropeFreqs);
}

void TransformerAttentionDesc::computeRopeCosSin(int nnXLen, int nnYLen, int paddedNNXYLen, std::vector<float>& cosTable, std::vector<float>& sinTable) const {
  if(!useRope)
    throw StringError("TransformerAttentionDesc::computeRopeCosSin called but useRope is false");

  int numPairs = qHeadDim / 2;

  if(learnableRope) {
    // Precompute from learnable frequencies: ropeFreqs is (numKVHeads, numPairs, 2) flattened
    // For each KV head, pair, and position, angle = x*freq_x + y*freq_y
    testAssert(ropeNumKVHeads == numKVHeads);
    testAssert(ropeNumPairs == numPairs);
    testAssert(ropeFreqs.size() == (size_t)(numKVHeads * numPairs * 2));

    cosTable.resize(numKVHeads * numPairs * paddedNNXYLen, 0.0f);
    sinTable.resize(numKVHeads * numPairs * paddedNNXYLen, 0.0f);

    for(int h = 0; h < numKVHeads; h++) {
      for(int p = 0; p < numPairs; p++) {
        float freqX = ropeFreqs[(h * numPairs + p) * 2 + 0];
        float freqY = ropeFreqs[(h * numPairs + p) * 2 + 1];
        for(int y = 0; y < nnYLen; y++) {
          for(int x = 0; x < nnXLen; x++) {
            int xy = y * nnXLen + x;
            float angle = (float)x * freqX + (float)y * freqY;
            int idx = (h * numPairs + p) * paddedNNXYLen + xy;
            cosTable[idx] = cosf(angle);
            sinTable[idx] = sinf(angle);
          }
        }
      }
    }
  }
  else {
    // Fixed RoPE from theta.
    // Python: freqs = 1/(theta^(arange(0, dimHalf, 2) / dimHalf)) where dimHalf = headDim/2
    // emb = cat([y*freqs, x*freqs]).repeat_interleave(2)
    // First numPairsPerDim pairs are height, next numPairsPerDim are width.
    int numPairsPerDim = numPairs / 2;
    int dimHalf = qHeadDim / 2;

    cosTable.resize(numPairs * paddedNNXYLen, 0.0f);
    sinTable.resize(numPairs * paddedNNXYLen, 0.0f);

    for(int p = 0; p < numPairs; p++) {
      for(int y = 0; y < nnYLen; y++) {
        for(int x = 0; x < nnXLen; x++) {
          int xy = y * nnXLen + x;
          float angle;
          if(p < numPairsPerDim) {
            float freq = 1.0f / powf(ropeTheta, (float)(2 * p) / (float)dimHalf);
            angle = (float)y * freq;
          } else {
            int pAdj = p - numPairsPerDim;
            float freq = 1.0f / powf(ropeTheta, (float)(2 * pAdj) / (float)dimHalf);
            angle = (float)x * freq;
          }
          int idx = p * paddedNNXYLen + xy;
          cosTable[idx] = cosf(angle);
          sinTable[idx] = sinf(angle);
        }
      }
    }
  }
}

//-----------------------------------------------------------------------------

TransformerFFNDesc::TransformerFFNDesc()
  : numChannels(0), ffnChannels(0), useSwiGLU(false)
{}

TransformerFFNDesc::TransformerFFNDesc(istream& in, bool binaryFloats) {
  in >> name;
  if(in.fail())
    throw StringError(name + ": transformer ffn block failed to parse name");

  in >> numChannels;
  in >> ffnChannels;
  int useSwiGLUInt;
  in >> useSwiGLUInt;
  useSwiGLU = (useSwiGLUInt != 0);

  if(in.fail())
    throw StringError(name + ": transformer ffn block failed to parse header");
  if(numChannels < 1 || ffnChannels < 1)
    throw StringError(name + ": transformer ffn channels must be positive");

  preLN = TransformerRMSNormDesc(in, binaryFloats);
  linear1 = MatMulLayerDesc(in, binaryFloats);
  if(useSwiGLU) {
    linearGate = MatMulLayerDesc(in, binaryFloats);
  }
  linear2 = MatMulLayerDesc(in, binaryFloats);

  if(linear1.inChannels != numChannels)
    throw StringError(name + Global::strprintf(": linear1.inChannels (%d) != numChannels (%d)", linear1.inChannels, numChannels));
  if(linear1.outChannels != ffnChannels)
    throw StringError(name + Global::strprintf(": linear1.outChannels (%d) != ffnChannels (%d)", linear1.outChannels, ffnChannels));
  if(useSwiGLU && linearGate.inChannels != numChannels)
    throw StringError(name + Global::strprintf(": linearGate.inChannels (%d) != numChannels (%d)", linearGate.inChannels, numChannels));
  if(useSwiGLU && linearGate.outChannels != ffnChannels)
    throw StringError(name + Global::strprintf(": linearGate.outChannels (%d) != ffnChannels (%d)", linearGate.outChannels, ffnChannels));
  if(linear2.inChannels != ffnChannels)
    throw StringError(name + Global::strprintf(": linear2.inChannels (%d) != ffnChannels (%d)", linear2.inChannels, ffnChannels));
  if(linear2.outChannels != numChannels)
    throw StringError(name + Global::strprintf(": linear2.outChannels (%d) != numChannels (%d)", linear2.outChannels, numChannels));

  if(in.fail())
    throw StringError(name + ": transformer ffn block parse failure (istream fail() return true)");
}

TransformerFFNDesc::TransformerFFNDesc(TransformerFFNDesc&& other) {
  *this = std::move(other);
}

TransformerFFNDesc& TransformerFFNDesc::operator=(TransformerFFNDesc&& other) {
  name = std::move(other.name);
  numChannels = other.numChannels;
  ffnChannels = other.ffnChannels;
  useSwiGLU = other.useSwiGLU;
  preLN = std::move(other.preLN);
  linear1 = std::move(other.linear1);
  linearGate = std::move(other.linearGate);
  linear2 = std::move(other.linear2);
  return *this;
}

int64_t TransformerFFNDesc::getNumParameters() const {
  return
    preLN.getNumParameters() +
    linear1.getNumParameters() +
    linearGate.getNumParameters() +  // empty when not using SwiGLU
    linear2.getNumParameters();
}

void TransformerFFNDesc::releaseWeights() {
  preLN.releaseWeights();
  linear1.releaseWeights();
  linearGate.releaseWeights();
  linear2.releaseWeights();
}

//-----------------------------------------------------------------------------

//KataGame fork (2026-11-03, the engine repository's abscls-ra93.3): hybrid3's patch block (desc.h), as
//export_model_pytorch.py's write_block writes it.
PatchTransformerBlockDesc::PatchTransformerBlockDesc()
  : posLen(0), patchSize(0), padBefore(0), padAfter(0), gridLen(0), trunkNumChannels(0), tokenNumChannels(0),
    numBlocks(0)
{}

PatchTransformerBlockDesc::PatchTransformerBlockDesc(istream& in, int modelVersion, bool binaryFloats) {
  in >> name;
  if(in.fail())
    throw StringError(name + ": patch transformer block failed to parse name");
  in >> posLen;
  in >> patchSize;
  in >> padBefore;
  in >> padAfter;
  in >> numBlocks;
  if(in.fail())
    throw StringError(name + ": patch transformer block failed to parse its header");
  if(posLen < 1 || patchSize < 1 || padBefore < 0 || padAfter < 0 || numBlocks < 1)
    throw StringError(name + Global::strprintf(
      ": patch transformer block: board %d, patch %d, padding %d and %d, %d blocks", posLen, patchSize, padBefore, padAfter, numBlocks));
  if((posLen + padBefore + padAfter) % patchSize != 0)
    throw StringError(name + Global::strprintf(
      ": the padded board (%d + %d + %d) is not a multiple of the patch (%d)", posLen, padBefore, padAfter, patchSize));
  gridLen = (posLen + padBefore + padAfter) / patchSize;

  packMul = MatMulLayerDesc(in, binaryFloats);
  const int patchArea = patchSize * patchSize;
  if(packMul.inChannels % patchArea != 0)
    throw StringError(name + Global::strprintf(
      ": packMul.inChannels (%d) is not a multiple of the patch's points (%d)", packMul.inChannels, patchArea));
  trunkNumChannels = packMul.inChannels / patchArea;
  tokenNumChannels = packMul.outChannels;

  parseResidualBlockStack(in, modelVersion, binaryFloats, name, numBlocks, tokenNumChannels, blocks);
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first != TRANSFORMER_ATTENTION_BLOCK_KIND && blocks[i].first != TRANSFORMER_FFN_BLOCK_KIND)
      throw StringError(name + ": a patch transformer block holds transformer attention and FFN blocks only");
  }

  postLN = TransformerRMSNormDesc(in, binaryFloats);
  unpackMul = MatMulLayerDesc(in, binaryFloats);
  if(postLN.numChannels != tokenNumChannels)
    throw StringError(name + Global::strprintf(": postLN.numChannels (%d) != tokenNumChannels (%d)", postLN.numChannels, tokenNumChannels));
  if(unpackMul.inChannels != tokenNumChannels)
    throw StringError(name + Global::strprintf(": unpackMul.inChannels (%d) != tokenNumChannels (%d)", unpackMul.inChannels, tokenNumChannels));
  if(unpackMul.outChannels != packMul.inChannels)
    throw StringError(name + Global::strprintf(": unpackMul.outChannels (%d) != packMul.inChannels (%d)", unpackMul.outChannels, packMul.inChannels));

  if(in.fail())
    throw StringError(name + ": patch transformer block parse failure (istream fail() return true)");
}

PatchTransformerBlockDesc::PatchTransformerBlockDesc(PatchTransformerBlockDesc&& other) {
  *this = std::move(other);
}

PatchTransformerBlockDesc& PatchTransformerBlockDesc::operator=(PatchTransformerBlockDesc&& other) {
  name = std::move(other.name);
  posLen = other.posLen;
  patchSize = other.patchSize;
  padBefore = other.padBefore;
  padAfter = other.padAfter;
  gridLen = other.gridLen;
  trunkNumChannels = other.trunkNumChannels;
  tokenNumChannels = other.tokenNumChannels;
  numBlocks = other.numBlocks;
  packMul = std::move(other.packMul);
  blocks = std::move(other.blocks);
  postLN = std::move(other.postLN);
  unpackMul = std::move(other.unpackMul);
  return *this;
}

double PatchTransformerBlockDesc::getSpatialConvDepth() const {
  //As the trunk counts its transformer blocks: 2 each, a crude idea of the model's size.
  return 2.0 * (double)blocks.size();
}

int64_t PatchTransformerBlockDesc::getNumParameters() const {
  int64_t numParameters = packMul.getNumParameters() + postLN.getNumParameters() + unpackMul.getNumParameters();
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND)
      numParameters += ((const TransformerAttentionDesc*)blocks[i].second.get())->getNumParameters();
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND)
      numParameters += ((const TransformerFFNDesc*)blocks[i].second.get())->getNumParameters();
    else
      ASSERT_UNREACHABLE;
  }
  return numParameters;
}

void PatchTransformerBlockDesc::releaseWeights() {
  packMul.releaseWeights();
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND)
      ((TransformerAttentionDesc*)blocks[i].second.get())->releaseWeights();
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND)
      ((TransformerFFNDesc*)blocks[i].second.get())->releaseWeights();
    else
      ASSERT_UNREACHABLE;
  }
  postLN.releaseWeights();
  unpackMul.releaseWeights();
}

//-----------------------------------------------------------------------------

static void parseResidualBlockStack(
  std::istream& in,
  int modelVersion,
  bool binaryFloats,
  const std::string& name,
  int numBlocks,
  int trunkNumChannels,
  std::vector<std::pair<int, unique_ptr_void>>& blocks
) {
  string kind;
  for(int i = 0; i < numBlocks; i++) {
    in >> kind;
    if(in.fail())
      throw StringError(name + ": failed to parse block kind");
    if(kind == "ordinary_block") {
      unique_ptr_void descPtr = make_unique_void(new ResidualBlockDesc(in,modelVersion,binaryFloats));
      ResidualBlockDesc& desc = *((ResidualBlockDesc*)descPtr.get());

      if(desc.preBN.numChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s preBN.numChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.preBN.numChannels,
                   trunkNumChannels));
      if(desc.finalConv.outChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s finalConv.outChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.finalConv.outChannels,
                   trunkNumChannels));

      blocks.emplace_back(ORDINARY_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "gpool_block") {
      unique_ptr_void descPtr = make_unique_void(new GlobalPoolingResidualBlockDesc(in, modelVersion, binaryFloats));
      GlobalPoolingResidualBlockDesc& desc = *((GlobalPoolingResidualBlockDesc*)descPtr.get());

      if(desc.preBN.numChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s preBN.numChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.preBN.numChannels,
                   trunkNumChannels));
      if(desc.finalConv.outChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s finalConv.outChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.finalConv.outChannels,
                   trunkNumChannels));

      blocks.emplace_back(GLOBAL_POOLING_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "nested_bottleneck_block") {
      unique_ptr_void descPtr = make_unique_void(new NestedBottleneckResidualBlockDesc(in,modelVersion,binaryFloats));
      NestedBottleneckResidualBlockDesc& desc = *((NestedBottleneckResidualBlockDesc*)descPtr.get());

      if(desc.preBN.numChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s preBN.numChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.preBN.numChannels,
                   trunkNumChannels));
      if(desc.postConv.outChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s postConv.outChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.postConv.outChannels,
                   trunkNumChannels));

      blocks.emplace_back(NESTED_BOTTLENECK_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "transformer_attention_block") {
      unique_ptr_void descPtr = make_unique_void(new TransformerAttentionDesc(in, binaryFloats));
      TransformerAttentionDesc& desc = *((TransformerAttentionDesc*)descPtr.get());

      if(desc.qProj.inChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s qProj.inChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.qProj.inChannels,
                   trunkNumChannels));
      if(desc.outProj.outChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s outProj.outChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.outProj.outChannels,
                   trunkNumChannels));

      blocks.emplace_back(TRANSFORMER_ATTENTION_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "transformer_ffn_block") {
      unique_ptr_void descPtr = make_unique_void(new TransformerFFNDesc(in, binaryFloats));
      TransformerFFNDesc& desc = *((TransformerFFNDesc*)descPtr.get());

      if(desc.numChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s numChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.numChannels,
                   trunkNumChannels));

      blocks.emplace_back(TRANSFORMER_FFN_BLOCK_KIND, std::move(descPtr));
    }
    else if(kind == "patch_transformer_block") {
      //KataGame fork (2026-11-03, the engine repository's abscls-ra93.3): hybrid3's patch block, in model version 24.
      if(modelVersion < 24)
        throw StringError(name + ": a patch_transformer_block needs model version 24, not " + Global::intToString(modelVersion));
      unique_ptr_void descPtr = make_unique_void(new PatchTransformerBlockDesc(in, modelVersion, binaryFloats));
      PatchTransformerBlockDesc& desc = *((PatchTransformerBlockDesc*)descPtr.get());

      if(desc.trunkNumChannels != trunkNumChannels)
        throw StringError(
          name + Global::strprintf(
                   ": %s trunkNumChannels (%d) != trunkNumChannels (%d)",
                   desc.name.c_str(),
                   desc.trunkNumChannels,
                   trunkNumChannels));

      blocks.emplace_back(PATCH_TRANSFORMER_BLOCK_KIND, std::move(descPtr));
    }
    else
      throw StringError(name + ": found unknown block kind: " + kind);

    if(in.fail())
      throw StringError(name + ": trunk istream fail after parsing block");
  }
}

//-----------------------------------------------------------------------------

SGFMetadataEncoderDesc::SGFMetadataEncoderDesc()
  : metaEncoderVersion(0),
    numInputMetaChannels(0)
{}

SGFMetadataEncoderDesc::SGFMetadataEncoderDesc(istream& in, int modelVersion, int metaEncVersion, bool binaryFloats) {
  in >> name;

  if(in.fail())
    throw StringError(name + ": sgf metadata encoder failed to parse name");

  metaEncoderVersion = metaEncVersion;
  in >> numInputMetaChannels;

  if(in.fail())
    throw StringError(name + ": sgf metadata encoder failed to parse num input channels");
  int expectedNumInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaEncoderVersion);
  if(numInputMetaChannels != expectedNumInputMetaChannels)
    throw StringError(
      name + Global::strprintf(": number of in channels (%d) did not match expected (%d)", numInputMetaChannels, expectedNumInputMetaChannels)
    );

  mul1 = MatMulLayerDesc(in,binaryFloats);
  bias1 = MatBiasLayerDesc(in,binaryFloats);
  act1 = ActivationLayerDesc(in,modelVersion);
  mul2 = MatMulLayerDesc(in,binaryFloats);
  bias2 = MatBiasLayerDesc(in,binaryFloats);
  act2 = ActivationLayerDesc(in,modelVersion);
  mul3 = MatMulLayerDesc(in,binaryFloats);

  if(in.fail())
    throw StringError(name + ": sgf metadata encoder istream fail after parsing layers");

  if(mul1.outChannels != bias1.numChannels)
    throw StringError(
      name +
      Global::strprintf(": mul1.outChannels (%d) != bias1.numChannels (%d)", mul1.outChannels, bias1.numChannels));

  if(mul2.inChannels != mul1.outChannels)
    throw StringError(
      name + Global::strprintf(
               ": mul2.inChannels (%d) != mul1.outChannels (%d)", mul2.inChannels, mul1.outChannels));

  if(mul2.outChannels != bias2.numChannels)
    throw StringError(
      name +
      Global::strprintf(": mul2.outChannels (%d) != bias2.numChannels (%d)", mul2.outChannels, bias2.numChannels));
  if(mul2.outChannels != mul3.inChannels)
    throw StringError(
      name +
      Global::strprintf(": mul2.outChannels (%d) != mul3.inChannels (%d)", mul2.outChannels, mul3.inChannels));
}

SGFMetadataEncoderDesc::~SGFMetadataEncoderDesc() {}

SGFMetadataEncoderDesc::SGFMetadataEncoderDesc(SGFMetadataEncoderDesc&& other) {
  *this = std::move(other);
}

SGFMetadataEncoderDesc& SGFMetadataEncoderDesc::operator=(SGFMetadataEncoderDesc&& other) {
  name = std::move(other.name);
  metaEncoderVersion = other.metaEncoderVersion;
  numInputMetaChannels = other.numInputMetaChannels;
  mul1 = std::move(other.mul1);
  bias1 = std::move(other.bias1);
  act1 = std::move(other.act1);
  mul2 = std::move(other.mul2);
  bias2 = std::move(other.bias2);
  act2 = std::move(other.act2);
  mul3 = std::move(other.mul3);
  return *this;
}

int64_t SGFMetadataEncoderDesc::getNumParameters() const {
  return
    mul1.getNumParameters() +
    bias1.getNumParameters() +
    mul2.getNumParameters() +
    bias2.getNumParameters() +
    mul3.getNumParameters();
}

void SGFMetadataEncoderDesc::releaseWeights() {
  mul1.releaseWeights();
  bias1.releaseWeights();
  mul2.releaseWeights();
  bias2.releaseWeights();
  mul3.releaseWeights();
}

//-----------------------------------------------------------------------------

TrunkDesc::TrunkDesc()
  : modelVersion(-1),
    numBlocks(0),
    trunkNumChannels(0),
    midNumChannels(0),
    regularNumChannels(0),
    gpoolNumChannels(0),
    metaEncoderVersion(0),
    trunkNormKind(TRUNK_NORM_KIND_STANDARD)
{}

TrunkDesc::TrunkDesc(istream& in, int vrsn, bool binaryFloats, int metaEncVersion) {
  in >> name;
  modelVersion = vrsn;
  in >> numBlocks;
  in >> trunkNumChannels;
  in >> midNumChannels;
  in >> regularNumChannels;
  int dilatedNumChannels; //unused
  in >> dilatedNumChannels;
  in >> gpoolNumChannels;

  metaEncoderVersion = metaEncVersion;

  trunkNormKind = TRUNK_NORM_KIND_STANDARD;
  if(modelVersion >= 15) {
    int unused = 0;
    in >> trunkNormKind;
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported trunk option B: " + Global::intToString(unused));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported trunk option C: " + Global::intToString(unused));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported trunk option D: " + Global::intToString(unused));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported trunk option E: " + Global::intToString(unused));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported trunk option F: " + Global::intToString(unused));
    if(in.fail())
      throw StringError(name + ": trunk failed to parse trunk norm kind / unused params");
    if(trunkNormKind != TRUNK_NORM_KIND_STANDARD && trunkNormKind != TRUNK_NORM_KIND_RMSNORM)
      throw StringError(name + ": unknown or unsupported trunk norm kind: " + Global::intToString(trunkNormKind));
  }

  if(in.fail())
    throw StringError(name + ": trunk failed to parse num blocks or various channel parameters");
  if(numBlocks < 1)
    throw StringError(name + ": trunk num blocks must be positive");
  if(
    trunkNumChannels <= 0 || midNumChannels <= 0 || regularNumChannels <= 0 ||
    gpoolNumChannels <= 0)
    throw StringError(name + ": all numbers of channels must be positive");

  initialConv = ConvLayerDesc(in,binaryFloats);
  if(initialConv.outChannels != trunkNumChannels)
    throw StringError(
      name + Global::strprintf(
               ": %s initialConv.outChannels (%d) != trunkNumChannels (%d)",
               initialConv.name.c_str(),
               initialConv.outChannels,
               trunkNumChannels));

  initialMatMul = MatMulLayerDesc(in,binaryFloats);
  if(initialMatMul.outChannels != trunkNumChannels)
    throw StringError(
      name + Global::strprintf(
               ": %s initialMatMul.outChannels (%d) != trunkNumChannels (%d)",
               initialMatMul.name.c_str(),
               initialMatMul.outChannels,
               trunkNumChannels));

  if(metaEncoderVersion > 0) {
    sgfMetadataEncoder = SGFMetadataEncoderDesc(in,modelVersion,metaEncoderVersion,binaryFloats);
    int numInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaEncoderVersion);
    if(numInputMetaChannels != sgfMetadataEncoder.mul1.inChannels)
      throw StringError(
        name + Global::strprintf(
               ": %s sgfMetadataEncoder.mul1.inChannels (%d) != numInputMetaChannels (%d)",
               sgfMetadataEncoder.name.c_str(),
               sgfMetadataEncoder.mul1.inChannels,
               numInputMetaChannels));
    if(sgfMetadataEncoder.mul3.outChannels != trunkNumChannels)
      throw StringError(
        name + Global::strprintf(
               ": %s sgfMetadataEncoder.mul3.outChannels (%d) != trunkNumChannels (%d)",
               sgfMetadataEncoder.name.c_str(),
               sgfMetadataEncoder.mul3.outChannels,
               trunkNumChannels));
  }

  parseResidualBlockStack(in, modelVersion, binaryFloats, name, numBlocks, trunkNumChannels, blocks);

  if(trunkNormKind == TRUNK_NORM_KIND_STANDARD) {
    trunkTipBN = BatchNormLayerDesc(in,binaryFloats);
    if(trunkTipBN.numChannels != trunkNumChannels)
      throw StringError(
        name + Global::strprintf(
                 ": trunkTipBN.numChannels (%d) != trunkNumChannels (%d)", trunkTipBN.numChannels, trunkNumChannels));
  }
  else {
    trunkTipRMSNorm = RMSNormLayerDesc(in,binaryFloats);
    if(trunkTipRMSNorm.numChannels != trunkNumChannels)
      throw StringError(
        name + Global::strprintf(
                 ": trunkTipRMSNorm.numChannels (%d) != trunkNumChannels (%d)", trunkTipRMSNorm.numChannels, trunkNumChannels));
  }
  trunkTipActivation = ActivationLayerDesc(in,modelVersion);

  if(in.fail())
    throw StringError(name + ": trunk istream fail after parsing tip");
}

TrunkDesc::~TrunkDesc() {
}

TrunkDesc::TrunkDesc(TrunkDesc&& other) {
  name = std::move(other.name);
  modelVersion = other.modelVersion;
  numBlocks = other.numBlocks;
  trunkNumChannels = other.trunkNumChannels;
  midNumChannels = other.midNumChannels;
  regularNumChannels = other.regularNumChannels;
  gpoolNumChannels = other.gpoolNumChannels;
  metaEncoderVersion = other.metaEncoderVersion;
  trunkNormKind = other.trunkNormKind;
  initialConv = std::move(other.initialConv);
  initialMatMul = std::move(other.initialMatMul);
  sgfMetadataEncoder = std::move(other.sgfMetadataEncoder);
  blocks = std::move(other.blocks);
  trunkTipBN = std::move(other.trunkTipBN);
  trunkTipRMSNorm = std::move(other.trunkTipRMSNorm);
  trunkTipActivation = std::move(other.trunkTipActivation);
}

TrunkDesc& TrunkDesc::operator=(TrunkDesc&& other) {
  name = std::move(other.name);
  modelVersion = other.modelVersion;
  numBlocks = other.numBlocks;
  trunkNumChannels = other.trunkNumChannels;
  midNumChannels = other.midNumChannels;
  regularNumChannels = other.regularNumChannels;
  gpoolNumChannels = other.gpoolNumChannels;
  metaEncoderVersion = other.metaEncoderVersion;
  trunkNormKind = other.trunkNormKind;
  initialConv = std::move(other.initialConv);
  initialMatMul = std::move(other.initialMatMul);
  sgfMetadataEncoder = std::move(other.sgfMetadataEncoder);
  blocks = std::move(other.blocks);
  trunkTipBN = std::move(other.trunkTipBN);
  trunkTipRMSNorm = std::move(other.trunkTipRMSNorm);
  trunkTipActivation = std::move(other.trunkTipActivation);
  return *this;
}

void TrunkDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(initialConv);
  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
      desc->iterConvLayers(f);
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->iterConvLayers(f);
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->iterConvLayers(f);
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      // No conv layers in transformer attention blocks
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      // No conv layers in transformer FFN blocks
    }
    else if(blocks[i].first == PATCH_TRANSFORMER_BLOCK_KIND) {
      // No conv layers in the patch block (KataGame fork)
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

double TrunkDesc::getSpatialConvDepth() const {
  double depth = 0;
  depth += initialConv.getSpatialConvDepth();

  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      const ResidualBlockDesc* desc = (const ResidualBlockDesc*)blocks[i].second.get();
      depth += desc->getSpatialConvDepth();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      const GlobalPoolingResidualBlockDesc* desc = (const GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      depth += desc->getSpatialConvDepth();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc* desc = (const NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      depth += desc->getSpatialConvDepth();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      // Transformer blocks don't technically contribute spatial conv depth but in practice
      // we count it as 2 for things that want to get a crude idea of model size.
      depth += 2;
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      // Transformer blocks don't technically contribute spatial conv depth but in practice
      // we count it as 2 for things that want to get a crude idea of model size.
      depth += 2;
    }
    else if(blocks[i].first == PATCH_TRANSFORMER_BLOCK_KIND) {
      const PatchTransformerBlockDesc* desc = (const PatchTransformerBlockDesc*)blocks[i].second.get();
      depth += desc->getSpatialConvDepth();
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  return depth;
}

int64_t TrunkDesc::getNumParameters() const {
  int64_t numParameters = 0;
  numParameters += initialConv.getNumParameters();
  numParameters += initialMatMul.getNumParameters();
  if(metaEncoderVersion > 0)
    numParameters += sgfMetadataEncoder.getNumParameters();

  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      const ResidualBlockDesc* desc = (const ResidualBlockDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      const GlobalPoolingResidualBlockDesc* desc = (const GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc* desc = (const NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      const TransformerAttentionDesc* desc = (const TransformerAttentionDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      const TransformerFFNDesc* desc = (const TransformerFFNDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else if(blocks[i].first == PATCH_TRANSFORMER_BLOCK_KIND) {
      const PatchTransformerBlockDesc* desc = (const PatchTransformerBlockDesc*)blocks[i].second.get();
      numParameters += desc->getNumParameters();
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  // Whichever trunk tip norm is unused has empty parameter vectors, so summing both is safe.
  numParameters += trunkTipBN.getNumParameters();
  numParameters += trunkTipRMSNorm.getNumParameters();
  return numParameters;
}

void TrunkDesc::transformToReduceActivations() {
  // Top-level per-channel scaling: extract factors from trunk tip BN and push into
  // adjacent layers. This requires a standard BatchNorm trunk tip and no immediate-child
  // transformer blocks (RMSNorm is not invariant to per-channel scaling).
  bool canDoTopLevelScaling = (trunkNormKind == TRUNK_NORM_KIND_STANDARD) && !blocksContainTransformer(blocks);

  if(canDoTopLevelScaling) {
    std::vector<float> channelFactors;
    std::vector<float> invChannelFactors;
    trunkTipBN.extractChannelFactorsAbsLtOneWithInverses(channelFactors,invChannelFactors);

    initialConv.scaleOutputChannels(channelFactors);
    initialMatMul.scaleOutputChannels(channelFactors);
    if(metaEncoderVersion > 0) {
      sgfMetadataEncoder.mul3.scaleOutputChannels(channelFactors);
    }

    for(size_t i = 0; i < blocks.size(); i++) {
      if(blocks[i].first == ORDINARY_BLOCK_KIND) {
        ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
        desc->preBN.scaleInputChannels(invChannelFactors);
        desc->finalConv.scaleOutputChannels(channelFactors);
      }
      else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
        GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
        desc->preBN.scaleInputChannels(invChannelFactors);
        desc->finalConv.scaleOutputChannels(channelFactors);
      }
      else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
        NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
        desc->preBN.scaleInputChannels(invChannelFactors);
        desc->postConv.scaleOutputChannels(channelFactors);
      }
      else {
        ASSERT_UNREACHABLE;
      }
    }
  }

  // Always recurse into child blocks for their own internal optimizations
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
      desc->transformToReduceActivations();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->transformToReduceActivations();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->transformToReduceActivations();
    }
    else if(isTransformerBlockKind(blocks[i].first)) {
      // No internal optimization needed for transformer blocks (nor for the KataGame fork's patch block)
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

void TrunkDesc::applyScale8ToReduceActivations() {
  std::vector<float> channelFactors(trunkNumChannels);
  for(int i = 0; i<trunkNumChannels; i++)
    channelFactors[i] = 0.125f;

  initialConv.scaleOutputChannels(channelFactors);
  initialMatMul.scaleOutputChannels(channelFactors);
  if(metaEncoderVersion > 0) {
    sgfMetadataEncoder.mul3.scaleOutputChannels(channelFactors);
  }

  trunkTipBN.applyScale8ToReduceActivations();
  trunkTipActivation.applyScale8ToReduceActivations();

  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
      desc->applyScale8ToReduceActivations();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->applyScale8ToReduceActivations();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->applyScale8ToReduceActivations();
    }
    else if(isTransformerBlockKind(blocks[i].first)) {
      // Should not be reached - ModelDesc::applyScale8 guards against models with transformers
      throw StringError("applyScale8ToReduceActivations called on trunk containing transformer blocks");
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
}

void TrunkDesc::releaseWeights() {
  initialConv.releaseWeights();
  initialMatMul.releaseWeights();
  if(metaEncoderVersion > 0)
    sgfMetadataEncoder.releaseWeights();
  for(int i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == ORDINARY_BLOCK_KIND) {
      ResidualBlockDesc* desc = (ResidualBlockDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == GLOBAL_POOLING_BLOCK_KIND) {
      GlobalPoolingResidualBlockDesc* desc = (GlobalPoolingResidualBlockDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      TransformerAttentionDesc* desc = (TransformerAttentionDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      TransformerFFNDesc* desc = (TransformerFFNDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else if(blocks[i].first == PATCH_TRANSFORMER_BLOCK_KIND) {
      PatchTransformerBlockDesc* desc = (PatchTransformerBlockDesc*)blocks[i].second.get();
      desc->releaseWeights();
    }
    else {
      ASSERT_UNREACHABLE;
    }
  }
  // Whichever trunk tip norm is unused has empty parameter vectors, so releasing both is safe.
  trunkTipBN.releaseWeights();
  trunkTipRMSNorm.releaseWeights();
}

//-----------------------------------------------------------------------------

PolicyHeadDesc::PolicyHeadDesc() : modelVersion(-1), auxVersion(0) {}

PolicyHeadDesc::PolicyHeadDesc(istream& in, int vrsn, bool binaryFloats) {
  in >> name;
  modelVersion = vrsn;

  if(in.fail())
    throw StringError(name + ": policy head failed to parse name");

  if(modelVersion >= 17) {
    in >> policyOutChannels;
    if(in.fail())
      throw StringError(name + ": policy head failed to parse policyOutChannels");
    // version 17 supports q value predictions based on whether channels are 2 (optimistic policy only) or 4 (optimistic policy + q winloss and score)
    if(policyOutChannels != 2 && policyOutChannels != 4)
      throw StringError(name + ": policy head got invalid policyOutChannels " + Global::intToString(policyOutChannels));
  }
  else if(modelVersion == 16)
    policyOutChannels = 4; // added q value predictions
  else if(modelVersion >= 12)
    policyOutChannels = 2;
  else
    policyOutChannels = 1;

  auxVersion = 0;
  if(modelVersion >= 17) {
    int unused = 0;
    //Enclosure fork (export stage 2): option A is the policy aux version (0: none; 1: outputs 1-4).
    in >> auxVersion;
    if(auxVersion < 0 || auxVersion > 1)
      throw StringError(name + ": unknown/unsupported policy option A (aux version): " + Global::intToString(auxVersion));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported policy option B: " + Global::intToString(unused));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported policy option C: " + Global::intToString(unused));
    if(in.fail())
      throw StringError(name + ": model failed to parse unused params");
  }

  p1Conv = ConvLayerDesc(in,binaryFloats);
  g1Conv = ConvLayerDesc(in,binaryFloats);
  g1BN = BatchNormLayerDesc(in,binaryFloats);
  g1Activation = ActivationLayerDesc(in,modelVersion);
  gpoolToBiasMul = MatMulLayerDesc(in,binaryFloats);
  p1BN = BatchNormLayerDesc(in,binaryFloats);
  p1Activation = ActivationLayerDesc(in,modelVersion);
  p2Conv = ConvLayerDesc(in,binaryFloats);
  gpoolToPassMul = MatMulLayerDesc(in,binaryFloats);
  if(modelVersion >= 15) {
    gpoolToPassBias = MatBiasLayerDesc(in,binaryFloats);
    passActivation = ActivationLayerDesc(in,modelVersion);
    gpoolToPassMul2 = MatMulLayerDesc(in,binaryFloats);
  }
  else {
    gpoolToPassBias = MatBiasLayerDesc();
    passActivation = ActivationLayerDesc();
    gpoolToPassMul2 = MatMulLayerDesc();
  }
  if(auxVersion >= 1) {
    p2ConvAux = ConvLayerDesc(in,binaryFloats);
    gpoolToPassMul2Aux = MatMulLayerDesc(in,binaryFloats);
  }

  if(in.fail())
    throw StringError(name + ": policy head istream fail after parsing layers");
  //Enclosure fork: POLICY_CHANNELS channels per policy output (channel = output * POLICY_CHANNELS + policy channel).
  //KataGame fork (abscls-shfz.11): in a game whose policy grows with its largest board (Tak), a network of another
  //board than the binary's has other channels, so the message names the board.
  if(p2Conv.outChannels != policyOutChannels * NNPos::POLICY_CHANNELS)
    throw StringError(name + Global::strprintf(
      ": p2Conv.outChannels (%d) != %d: the network's policy is not this binary's, which has %d channels a point on "
      "its largest board, %d x %d (a network of another largest board or of another game)",
      p2Conv.outChannels, policyOutChannels * NNPos::POLICY_CHANNELS, NNPos::POLICY_CHANNELS, NNPos::MAX_BOARD_LEN,
      NNPos::MAX_BOARD_LEN));
  if(auxVersion >= 1) {
    if(p2ConvAux.inChannels != p2Conv.inChannels || p2ConvAux.outChannels != NUM_AUX_POLICIES * NNPos::POLICY_CHANNELS)
      throw StringError(name + ": p2ConvAux must map p1's channels to the aux policies");
    if(gpoolToPassMul2Aux.inChannels != gpoolToPassMul2.inChannels || gpoolToPassMul2Aux.outChannels != NUM_AUX_POLICIES)
      throw StringError(name + ": gpoolToPassMul2Aux must map the pass features to the aux policies");
  }

  if(p1Conv.outChannels != p1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": p1Conv.outChannels (%d) != p1BN.numChannels (%d)", p1Conv.outChannels, p1BN.numChannels));
  if(g1Conv.outChannels != g1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": g1Conv.outChannels (%d) != g1BN.numChannels (%d)", g1Conv.outChannels, g1BN.numChannels));
  if(gpoolToBiasMul.inChannels != g1BN.numChannels * 3)
    throw StringError(
      name + Global::strprintf(
               ": gpoolToBiasMul.inChannels (%d) != g1BN.numChannels*3 (%d)",
               gpoolToBiasMul.inChannels,
               g1BN.numChannels * 3));
  if(gpoolToBiasMul.outChannels != p1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(
        ": gpoolToBiasMul.outChannels (%d) != p1BN.numChannels (%d)", gpoolToBiasMul.outChannels, p1BN.numChannels));
  if(p2Conv.inChannels != p1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": p2Conv.inChannels (%d) != p1BN.numChannels (%d)", p2Conv.inChannels, p1BN.numChannels));
  if(gpoolToPassMul.inChannels != g1BN.numChannels * 3)
    throw StringError(
      name + Global::strprintf(
               ": gpoolToPassMul.inChannels (%d) != g1BN.numChannels*3 (%d)",
               gpoolToPassMul.inChannels,
               g1BN.numChannels * 3));
  if(modelVersion >= 15) {
    if(gpoolToPassMul.outChannels != gpoolToPassBias.numChannels)
      throw StringError(name + Global::strprintf(": gpoolToPassMul.outChannels (%d) != gpoolToPassBias.numChannels (%d)", gpoolToPassMul.outChannels, gpoolToPassBias.numChannels));
    if(gpoolToPassMul.outChannels != gpoolToPassMul2.inChannels)
      throw StringError(name + Global::strprintf(": gpoolToPassMul.outChannels (%d) != gpoolToPassMul2.inChannels (%d)", gpoolToPassMul.outChannels, gpoolToPassMul2.inChannels));
    if(gpoolToPassMul.outChannels != p1Conv.outChannels)
      throw StringError(name + Global::strprintf(": gpoolToPassMul.outChannels (%d) != p1Conv.outChannels (%d)", gpoolToPassMul.outChannels, p1Conv.outChannels));
    if(gpoolToPassMul2.outChannels != policyOutChannels)
      throw StringError(name + Global::strprintf(": gpoolToPassMul2.outChannels (%d) != %d", gpoolToPassMul2.outChannels, policyOutChannels));
  }
  else {
    if(gpoolToPassMul.outChannels != policyOutChannels)
      throw StringError(name + Global::strprintf(": gpoolToPassMul.outChannels (%d) != %d", gpoolToPassMul.outChannels, policyOutChannels));
  }
}

PolicyHeadDesc::~PolicyHeadDesc() {}

PolicyHeadDesc::PolicyHeadDesc(PolicyHeadDesc&& other) {
  *this = std::move(other);
}

PolicyHeadDesc& PolicyHeadDesc::operator=(PolicyHeadDesc&& other) {
  name = std::move(other.name);
  modelVersion = other.modelVersion;
  policyOutChannels = other.policyOutChannels;
  p1Conv = std::move(other.p1Conv);
  g1Conv = std::move(other.g1Conv);
  g1BN = std::move(other.g1BN);
  g1Activation = std::move(other.g1Activation);
  gpoolToBiasMul = std::move(other.gpoolToBiasMul);
  p1BN = std::move(other.p1BN);
  p1Activation = std::move(other.p1Activation);
  p2Conv = std::move(other.p2Conv);
  gpoolToPassMul = std::move(other.gpoolToPassMul);
  gpoolToPassBias = std::move(other.gpoolToPassBias);
  passActivation = std::move(other.passActivation);
  gpoolToPassMul2 = std::move(other.gpoolToPassMul2);
  auxVersion = other.auxVersion;
  p2ConvAux = std::move(other.p2ConvAux);
  gpoolToPassMul2Aux = std::move(other.gpoolToPassMul2Aux);
  return *this;
}

void PolicyHeadDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(p1Conv);
  f(g1Conv);
  f(p2Conv);
  if(auxVersion >= 1)
    f(p2ConvAux);
}

int64_t PolicyHeadDesc::getNumParameters() const {
  return
    p1Conv.getNumParameters() +
    g1Conv.getNumParameters() +
    g1BN.getNumParameters() +
    gpoolToBiasMul.getNumParameters() +
    p1BN.getNumParameters() +
    p2Conv.getNumParameters() +
    gpoolToPassMul.getNumParameters() +
    gpoolToPassBias.getNumParameters() +
    gpoolToPassMul2.getNumParameters() +  // empty for older model versions
    (auxVersion >= 1 ? p2ConvAux.getNumParameters() + gpoolToPassMul2Aux.getNumParameters() : 0);
}


void PolicyHeadDesc::transformToReduceActivations() {
  // Merge in any multiplications by values less than 1.0 to happen earlier.
  {
    std::vector<float> channelFactors;
    p1BN.extractChannelFactorsAbsLtOne(channelFactors);
    p1Conv.scaleOutputChannels(channelFactors);
    gpoolToBiasMul.scaleOutputChannels(channelFactors);
  }
  {
    std::vector<float> channelFactors;
    g1BN.extractChannelFactorsAbsLtOne(channelFactors);
    g1Conv.scaleOutputChannels(channelFactors);
  }
}

void PolicyHeadDesc::applyScale8ToReduceActivations() {
  g1BN.applyScale8ToReduceActivations();
  g1Activation.applyScale8ToReduceActivations();
  p1BN.applyScale8ToReduceActivations();
  p1Activation.applyScale8ToReduceActivations();
  gpoolToPassBias.applyScale8ToReduceActivations();
  passActivation.applyScale8ToReduceActivations();
}

void PolicyHeadDesc::releaseWeights() {
  p1Conv.releaseWeights();
  g1Conv.releaseWeights();
  g1BN.releaseWeights();
  gpoolToBiasMul.releaseWeights();
  p1BN.releaseWeights();
  p2Conv.releaseWeights();
  gpoolToPassMul.releaseWeights();
  gpoolToPassBias.releaseWeights();
  gpoolToPassMul2.releaseWeights();
  if(auxVersion >= 1) {
    p2ConvAux.releaseWeights();
    gpoolToPassMul2Aux.releaseWeights();
  }
}

//-----------------------------------------------------------------------------

RegretHeadDesc::RegretHeadDesc() {}

RegretHeadDesc::RegretHeadDesc(istream& in, int vrsn, bool binaryFloats, int numOutputs) {
  in >> name;
  if(in.fail())
    throw StringError(name + ": regret head failed to parse name");
  conv1 = ConvLayerDesc(in,binaryFloats);
  bn1 = BatchNormLayerDesc(in,binaryFloats);
  act1 = ActivationLayerDesc(in,vrsn);
  mul2 = MatMulLayerDesc(in,binaryFloats);
  bias2 = MatBiasLayerDesc(in,binaryFloats);
  act2 = ActivationLayerDesc(in,vrsn);
  mul3 = MatMulLayerDesc(in,binaryFloats);
  bias3 = MatBiasLayerDesc(in,binaryFloats);
  if(in.fail())
    throw StringError(name + ": regret head istream fail after parsing layers");
  if(conv1.outChannels != bn1.numChannels)
    throw StringError(name + ": conv1.outChannels != bn1.numChannels");
  if(mul2.inChannels != bn1.numChannels * 3)
    throw StringError(name + ": mul2.inChannels != bn1.numChannels * 3");
  if(mul2.outChannels != bias2.numChannels || mul2.outChannels != mul3.inChannels)
    throw StringError(name + ": mul2.outChannels does not match bias2 and mul3");
  if(mul3.outChannels != numOutputs || bias3.numChannels != numOutputs)
    throw StringError(name + Global::strprintf(": this head has %d output(s)", numOutputs));
}

RegretHeadDesc::~RegretHeadDesc() {}

RegretHeadDesc::RegretHeadDesc(RegretHeadDesc&& other) {
  *this = std::move(other);
}

RegretHeadDesc& RegretHeadDesc::operator=(RegretHeadDesc&& other) {
  name = std::move(other.name);
  conv1 = std::move(other.conv1);
  bn1 = std::move(other.bn1);
  act1 = std::move(other.act1);
  mul2 = std::move(other.mul2);
  bias2 = std::move(other.bias2);
  act2 = std::move(other.act2);
  mul3 = std::move(other.mul3);
  bias3 = std::move(other.bias3);
  return *this;
}

int64_t RegretHeadDesc::getNumParameters() const {
  return conv1.getNumParameters() + bn1.getNumParameters() + mul2.getNumParameters() + bias2.getNumParameters() +
    mul3.getNumParameters() + bias3.getNumParameters();
}

void RegretHeadDesc::applyScale8ToReduceActivations() {
  bn1.applyScale8ToReduceActivations();
  act1.applyScale8ToReduceActivations();
  bias2.applyScale8ToReduceActivations();
  act2.applyScale8ToReduceActivations();
  bias3.applyScale8ToReduceActivations();
}

void RegretHeadDesc::releaseWeights() {
  conv1.releaseWeights();
  bn1.releaseWeights();
  mul2.releaseWeights();
  bias2.releaseWeights();
  mul3.releaseWeights();
  bias3.releaseWeights();
}

ValueHeadDesc::ValueHeadDesc()
  : modelVersion(-1), auxVersion(0), scoreBeliefLen(0), scoreBinWidth(0.0f), scoreOffsetScale(0.0f), intrinsicVersion(0),
    endingVersion(0) {}

ValueHeadDesc::ValueHeadDesc(istream& in, int vrsn, bool binaryFloats) {
  in >> name;
  modelVersion = vrsn;

  if(in.fail())
    throw StringError(name + ": value head failed to parse name");

  auxVersion = 0;
  intrinsicVersion = 0;
  endingVersion = 0;
  if(modelVersion >= 17) {
    //Enclosure fork: option A is the aux version (the exported training-only outputs; 0: none).
    in >> auxVersion;
    if(auxVersion < 0 || auxVersion > 2)
      throw StringError(name + ": unknown/unsupported value option A (aux version): " + Global::intToString(auxVersion));
    //KataGame fork (2026-10-29): option B is the version of AZdb's intrinsic value head (0: none).
    in >> intrinsicVersion;
    if(intrinsicVersion < 0 || intrinsicVersion > 1)
      throw StringError(name + ": unknown/unsupported value option B (intrinsic head version): " +
                        Global::intToString(intrinsicVersion));
    //KataGame fork (abscls-shfz.49): option C is the version of the ending head (0: none). Every file before it wrote
    //0 here, so it loads as before, and a binary before it refuses a file with the head.
    in >> endingVersion;
    if(endingVersion < 0 || endingVersion > 1)
      throw StringError(name + ": unknown/unsupported value option C (ending head version): " +
                        Global::intToString(endingVersion));
    if(in.fail())
      throw StringError(name + ": model failed to parse unused params");
  }

  v1Conv = ConvLayerDesc(in,binaryFloats);
  v1BN = BatchNormLayerDesc(in,binaryFloats);
  v1Activation = ActivationLayerDesc(in,modelVersion);
  v2Mul = MatMulLayerDesc(in,binaryFloats);
  v2Bias = MatBiasLayerDesc(in,binaryFloats);
  v2Activation = ActivationLayerDesc(in,modelVersion);
  v3Mul = MatMulLayerDesc(in,binaryFloats);
  v3Bias = MatBiasLayerDesc(in,binaryFloats);

  sv3Mul = MatMulLayerDesc(in,binaryFloats);
  sv3Bias = MatBiasLayerDesc(in,binaryFloats);
  vOwnershipConv = ConvLayerDesc(in,binaryFloats);

  if(auxVersion >= 1) {
    auxTrunkConv = ConvLayerDesc(in,binaryFloats);
    auxScoringConv = ConvLayerDesc(in,binaryFloats);
    auxValueMul = MatMulLayerDesc(in,binaryFloats);
    auxValueBias = MatBiasLayerDesc(in,binaryFloats);
    int numRegretHeads = 0;
    in >> numRegretHeads;
    //0, 2 (the regret value and ranking), or 4 (then the swing value and ranking, Enclosure fork 2026-10-11).
    if(in.fail() || (numRegretHeads != 0 && numRegretHeads != 2 && numRegretHeads != 4))
      throw StringError(name + ": number of regret heads must be 0, 2 or 4, got " + Global::intToString(numRegretHeads));
    regretHeads.reserve(numRegretHeads);
    for(int i = 0; i < numRegretHeads; i++)
      regretHeads.push_back(RegretHeadDesc(in,modelVersion,binaryFloats));
  }
  scoreBeliefLen = 0;
  scoreBinWidth = 0.0f;
  scoreOffsetScale = 0.0f;
  if(auxVersion >= 2) {
    in >> scoreBeliefLen;
    in >> scoreBinWidth;
    in >> scoreOffsetScale;
    if(in.fail() || scoreBeliefLen <= 0 || scoreBeliefLen % 2 != 0 || !(scoreBinWidth > 0.0f))
      throw StringError(name + ": failed to parse the score belief's length and bin width");
    //Enclosure fork: NNEvaluator reads the score belief's own weights, so its small layers keep them always.
    struct KeepWeights {
      istream& in;
      long was;
      KeepWeights(istream& s) : in(s), was(s.iword(shapesOnlyIndex())) { in.iword(shapesOnlyIndex()) = 0; }
      ~KeepWeights() { in.iword(shapesOnlyIndex()) = was; }
    } keepWeights(in);
    sbS2Mul = MatMulLayerDesc(in,binaryFloats);
    sbS2Bias = MatBiasLayerDesc(in,binaryFloats);
    sbS2OffMul = MatMulLayerDesc(in,binaryFloats);
    sbS3Mul = MatMulLayerDesc(in,binaryFloats);
    sbS3Bias = MatBiasLayerDesc(in,binaryFloats);
    sbMixMul = MatMulLayerDesc(in,binaryFloats);
    sbMixBias = MatBiasLayerDesc(in,binaryFloats);
  }
  //KataGame fork (2026-10-29): AZdb's intrinsic value head, outputs A and B.
  if(intrinsicVersion >= 1)
    intrinsicHead = RegretHeadDesc(in,modelVersion,binaryFloats,2);
  //KataGame fork (abscls-shfz.49): the ending head's logits from v2.
  if(endingVersion >= 1) {
    endingMul = MatMulLayerDesc(in,binaryFloats);
    endingBias = MatBiasLayerDesc(in,binaryFloats);
  }

  if(in.fail())
    throw StringError(name + ": value head istream fail after parsing layers");

  if(v1Conv.outChannels != v1BN.numChannels)
    throw StringError(
      name +
      Global::strprintf(": v1Conv.outChannels (%d) != v1BN.numChannels (%d)", v1Conv.outChannels, v1BN.numChannels));

  if(v2Mul.inChannels != v1BN.numChannels * 3)
    throw StringError(
      name + Global::strprintf(
               ": v2Mul.inChannels (%d) != v1BN.numChannels*3 (%d)", v2Mul.inChannels, v1BN.numChannels * 3));

  if(v2Mul.outChannels != v2Bias.numChannels)
    throw StringError(
      name +
      Global::strprintf(": v2Mul.outChannels (%d) != v2Bias.numChannels (%d)", v2Mul.outChannels, v2Bias.numChannels));
  if(v2Mul.outChannels != v3Mul.inChannels)
    throw StringError(
      name +
      Global::strprintf(": v2Mul.outChannels (%d) != v3Mul.inChannels (%d)", v2Mul.outChannels, v3Mul.inChannels));
  if(v3Mul.outChannels != 3)
    throw StringError(name + Global::strprintf(": v3Mul.outChannels (%d) != 3", v3Mul.outChannels));
  if(v3Bias.numChannels != 3)
    throw StringError(name + Global::strprintf(": v3Bias.numChannels (%d) != 3", v3Bias.numChannels));

  if(sv3Mul.inChannels != v2Mul.outChannels)
    throw StringError(
      name +
      Global::strprintf(": sv3Mul.inChannels (%d) != v2Mul.outChannels (%d)", sv3Mul.inChannels, v2Mul.outChannels));

  if(modelVersion >= 9) {
    if(sv3Mul.outChannels != 6)
      throw StringError(name + Global::strprintf(": sv3Mul.outChannels (%d) != 6", sv3Mul.outChannels));
    if(sv3Bias.numChannels != 6)
      throw StringError(name + Global::strprintf(": sv3Bias.numChannels (%d) != 6", sv3Bias.numChannels));
  }
  else if(modelVersion >= 8) {
    if(sv3Mul.outChannels != 4)
      throw StringError(name + Global::strprintf(": sv3Mul.outChannels (%d) != 4", sv3Mul.outChannels));
    if(sv3Bias.numChannels != 4)
      throw StringError(name + Global::strprintf(": sv3Bias.numChannels (%d) != 4", sv3Bias.numChannels));
  }
  else if(modelVersion >= 4) {
    if(sv3Mul.outChannels != 2)
      throw StringError(name + Global::strprintf(": sv3Mul.outChannels (%d) != 2", sv3Mul.outChannels));
    if(sv3Bias.numChannels != 2)
      throw StringError(name + Global::strprintf(": sv3Bias.numChannels (%d) != 2", sv3Bias.numChannels));
  }
  else {
    if(sv3Mul.outChannels != 1)
      throw StringError(name + Global::strprintf(": sv3Mul.outChannels (%d) != 1", sv3Mul.outChannels));
    if(sv3Bias.numChannels != 1)
      throw StringError(name + Global::strprintf(": sv3Bias.numChannels (%d) != 1", sv3Bias.numChannels));
  }

  if(vOwnershipConv.inChannels != v1Conv.outChannels)
    throw StringError(
      name + Global::strprintf(
               ": vOwnershipConv.outChannels (%d) != v1Conv.outChannels (%d)",
               vOwnershipConv.inChannels,
               v1Conv.outChannels));
  if(vOwnershipConv.outChannels != 1)
    throw StringError(name + Global::strprintf(": vOwnershipConv.outChannels (%d) != 1", vOwnershipConv.outChannels));

  if(auxVersion >= 1) {
    if(auxTrunkConv.inChannels != v1Conv.inChannels || auxTrunkConv.outChannels != 8)
      throw StringError(name + ": auxTrunkConv must map the trunk's channels to 8");
    if(auxScoringConv.inChannels != v1Conv.outChannels || auxScoringConv.outChannels != 1)
      throw StringError(name + ": auxScoringConv must map v1's channels to 1");
    if(auxValueMul.inChannels != v2Mul.outChannels || auxValueMul.outChannels != 12 || auxValueBias.numChannels != 12)
      throw StringError(name + ": auxValueMul must map v2's channels to 12");
    for(const RegretHeadDesc& r: regretHeads)
      if(r.conv1.inChannels != v1Conv.inChannels)
        throw StringError(name + ": " + r.name + " must read the trunk's channels");
  }
  if(auxVersion >= 2) {
    const int c = sbS2Mul.outChannels;
    const int k = sbS3Mul.outChannels;
    if(sbS2Mul.inChannels != v2Mul.inChannels || sbS2Bias.numChannels != c)
      throw StringError(name + ": sbS2Mul must map the pooled v1 features to c_sv2");
    if(sbS2OffMul.inChannels != 1 || sbS2OffMul.outChannels != c)
      throw StringError(name + ": sbS2OffMul must map 1 to c_sv2");
    if(sbS3Mul.inChannels != c || sbS3Bias.numChannels != k)
      throw StringError(name + ": sbS3Mul must map c_sv2 to the components");
    if(sbMixMul.inChannels != v2Mul.inChannels || sbMixMul.outChannels != k || sbMixBias.numChannels != k)
      throw StringError(name + ": sbMixMul must map the pooled v1 features to the components");
  }
  if(intrinsicVersion >= 1 && intrinsicHead.conv1.inChannels != v1Conv.inChannels)
    throw StringError(name + ": " + intrinsicHead.name + " must read the trunk's channels");
  //The head's classes are the build's game's (a game without them takes no head).
  if(endingVersion >= 1 &&
     (endingMul.inChannels != v2Mul.outChannels || endingBias.numChannels != endingMul.outChannels ||
      NNPos::ENDING_CLASSES <= 0 || endingMul.outChannels != NNPos::ENDING_CLASSES))
    throw StringError(name + Global::strprintf(": the ending head must map v2 (%d) to the game's %d ending classes, "
                                               "got %d to %d", v2Mul.outChannels, NNPos::ENDING_CLASSES,
                                               endingMul.inChannels, endingMul.outChannels));
}

ValueHeadDesc::~ValueHeadDesc() {}

ValueHeadDesc::ValueHeadDesc(ValueHeadDesc&& other) {
  *this = std::move(other);
}

ValueHeadDesc& ValueHeadDesc::operator=(ValueHeadDesc&& other) {
  name = std::move(other.name);
  modelVersion = other.modelVersion;
  v1Conv = std::move(other.v1Conv);
  v1BN = std::move(other.v1BN);
  v1Activation = std::move(other.v1Activation);
  v2Mul = std::move(other.v2Mul);
  v2Bias = std::move(other.v2Bias);
  v2Activation = std::move(other.v2Activation);
  v3Mul = std::move(other.v3Mul);
  v3Bias = std::move(other.v3Bias);
  sv3Mul = std::move(other.sv3Mul);
  sv3Bias = std::move(other.sv3Bias);
  vOwnershipConv = std::move(other.vOwnershipConv);
  auxVersion = other.auxVersion;
  auxTrunkConv = std::move(other.auxTrunkConv);
  auxScoringConv = std::move(other.auxScoringConv);
  auxValueMul = std::move(other.auxValueMul);
  auxValueBias = std::move(other.auxValueBias);
  regretHeads = std::move(other.regretHeads);
  scoreBeliefLen = other.scoreBeliefLen;
  scoreBinWidth = other.scoreBinWidth;
  scoreOffsetScale = other.scoreOffsetScale;
  sbS2Mul = std::move(other.sbS2Mul);
  sbS2Bias = std::move(other.sbS2Bias);
  sbS2OffMul = std::move(other.sbS2OffMul);
  sbS3Mul = std::move(other.sbS3Mul);
  sbS3Bias = std::move(other.sbS3Bias);
  sbMixMul = std::move(other.sbMixMul);
  sbMixBias = std::move(other.sbMixBias);
  intrinsicVersion = other.intrinsicVersion;
  intrinsicHead = std::move(other.intrinsicHead);
  endingVersion = other.endingVersion;
  endingMul = std::move(other.endingMul);
  endingBias = std::move(other.endingBias);
  return *this;
}

void ValueHeadDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  f(v1Conv);
  f(vOwnershipConv);
  if(auxVersion >= 1) {
    f(auxTrunkConv);
    f(auxScoringConv);
    for(const RegretHeadDesc& r: regretHeads)
      f(r.conv1);
  }
  if(intrinsicVersion >= 1)
    f(intrinsicHead.conv1);
}

static int64_t regretHeadsNumParameters(const std::vector<RegretHeadDesc>& heads) {
  int64_t n = 0;
  for(const RegretHeadDesc& r: heads)
    n += r.getNumParameters();
  return n;
}

int64_t ValueHeadDesc::getNumParameters() const {
  return
    v1Conv.getNumParameters() +
    v1BN.getNumParameters() +
    v2Mul.getNumParameters() +
    v2Bias.getNumParameters() +
    v3Mul.getNumParameters() +
    v3Bias.getNumParameters() +
    sv3Mul.getNumParameters() +
    sv3Bias.getNumParameters() +
    vOwnershipConv.getNumParameters() +
    (auxVersion >= 1 ?
     auxTrunkConv.getNumParameters() + auxScoringConv.getNumParameters() +
     auxValueMul.getNumParameters() + auxValueBias.getNumParameters() : 0) +
    regretHeadsNumParameters(regretHeads) +
    (intrinsicVersion >= 1 ? intrinsicHead.getNumParameters() : 0) +
    (endingVersion >= 1 ? endingMul.getNumParameters() + endingBias.getNumParameters() : 0) +
    (auxVersion >= 2 ?
     sbS2Mul.getNumParameters() + sbS2Bias.getNumParameters() + sbS2OffMul.getNumParameters() +
     sbS3Mul.getNumParameters() + sbS3Bias.getNumParameters() + sbMixMul.getNumParameters() + sbMixBias.getNumParameters() : 0);
}

void ValueHeadDesc::transformToReduceActivations() {
  // Merge in any multiplications by values less than 1.0 to happen earlier.
  std::vector<float> channelFactors;
  v1BN.extractChannelFactorsAbsLtOne(channelFactors);
  v1Conv.scaleOutputChannels(channelFactors);
}


void ValueHeadDesc::applyScale8ToReduceActivations() {
  v1BN.applyScale8ToReduceActivations();
  v1Activation.applyScale8ToReduceActivations();
  v2Bias.applyScale8ToReduceActivations();
  v2Activation.applyScale8ToReduceActivations();
  v3Bias.applyScale8ToReduceActivations();
  sv3Bias.applyScale8ToReduceActivations();
  //Enclosure fork: the aux outputs and the regret heads read scaled activations like the rest; their biases and
  //activations scale the same way, and their outputs come out scaled by 1/8 (outputScaleMultiplier undoes it).
  if(auxVersion >= 1)
    auxValueBias.applyScale8ToReduceActivations();
  for(RegretHeadDesc& r: regretHeads)
    r.applyScale8ToReduceActivations();
  if(intrinsicVersion >= 1)
    intrinsicHead.applyScale8ToReduceActivations();
  //KataGame fork (abscls-shfz.49): the ending head reads v2, scaled like the rest, so its bias scales too.
  if(endingVersion >= 1)
    endingBias.applyScale8ToReduceActivations();
  //Export stage 2: the backend's part of the score belief (s2 and the mixture logits) reads the pooled v1 features,
  //scaled like the rest, so its biases scale too; NNEvaluator multiplies them back (outputScaleMultiplier) and does
  //the rest with the unscaled weights it copied at load.
  if(auxVersion >= 2) {
    sbS2Bias.applyScale8ToReduceActivations();
    sbMixBias.applyScale8ToReduceActivations();
  }
}

void ValueHeadDesc::releaseWeights() {
  v1Conv.releaseWeights();
  v1BN.releaseWeights();
  v2Mul.releaseWeights();
  v2Bias.releaseWeights();
  v3Mul.releaseWeights();
  v3Bias.releaseWeights();
  sv3Mul.releaseWeights();
  sv3Bias.releaseWeights();
  vOwnershipConv.releaseWeights();
  if(auxVersion >= 1) {
    auxTrunkConv.releaseWeights();
    auxScoringConv.releaseWeights();
    auxValueMul.releaseWeights();
    auxValueBias.releaseWeights();
  }
  for(RegretHeadDesc& r: regretHeads)
    r.releaseWeights();
  if(intrinsicVersion >= 1)
    intrinsicHead.releaseWeights();
  if(endingVersion >= 1) {
    endingMul.releaseWeights();
    endingBias.releaseWeights();
  }
  if(auxVersion >= 2) {
    sbS2Mul.releaseWeights();
    sbS2Bias.releaseWeights();
    sbS2OffMul.releaseWeights();
    sbS3Mul.releaseWeights();
    sbS3Bias.releaseWeights();
    sbMixMul.releaseWeights();
    sbMixBias.releaseWeights();
  }
}

//-----------------------------------------------------------------------------

ModelPostProcessParams::ModelPostProcessParams()
  : tdScoreMultiplier(20.0),
    scoreMeanMultiplier(20.0),
    scoreStdevMultiplier(20.0),
    leadMultiplier(20.0),
    varianceTimeMultiplier(40.0),
    shorttermValueErrorMultiplier(0.25),
    shorttermScoreErrorMultiplier(30.0),
    outputScaleMultiplier(1.0f)
{}
ModelPostProcessParams::~ModelPostProcessParams()
{}

//-----------------------------------------------------------------------------

void ModelDesc::checkNameValid(const string& name) {
  if(name.size() <= 0)
    throw StringError("Model name is empty, a nonempty model name is required");
  if(name.size() > 96)
    throw StringError("Model name is too long (" + Global::intToString((int)name.size()) + " chars, max 96): " + name);
  for(char c : name) {
    bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    if(!ok)
      throw StringError("Model name must contain only alphanumeric characters, underscores, and hyphens: " + name);
  }
}

ModelDesc::ArchSummary::ArchSummary()
  : present(false),
    trunkSpatialConvDepth(0.0),
    numParameters(0),
    hasAnyTransformerBlocks(false),
    hasAnyNestedBottleneckBlocks(false)
{}

ModelDesc::ModelDesc()
  : modelVersion(-1),
    numInputChannels(0),
    numInputGlobalChannels(0),
    numInputMetaChannels(0),
    numPolicyChannels(0),
    numValueChannels(0),
    numScoreValueChannels(0),
    numOwnershipChannels(0),
    metaEncoderVersion(0),
    preferPassAliveUnderSuicideRules(false),
    preferExcludeTerritoryAdjacentToAtari(false),
    modelMarksLeadTrained(false),
    postProcessParams(),
    archSummary()
{}

//Enclosure fork: the model's game is the name in its option H, the name that the build option GAME gives the game, or
//0 for Enclosure's, as in every file from before the game interface. A binary plays one game, so it refuses another
//game's network.
static void checkModelGame(const string& modelName, const string& option) {
  const bool unnamed = option == "0";
  if(!unnamed && (Global::isDigit(option[0]) || option[0] == '-'))
    throw StringError(modelName + ": unknown/unsupported model option H: " + option);
  const string game = unnamed ? string(GameInterface::UNNAMED_MODEL_GAME) : option;
  if(game != GameRules::NAME)
    throw StringError(
      modelName + ": the network is for the game " + game + (unnamed ? " (0 in its file)" : "") +
      ", and this binary plays " + GameRules::NAME);
}

ModelDesc::ModelDesc(istream& in, const string& sha256_, bool binaryFloats) {
  in >> name;
  sha256 = sha256_;
  in >> modelVersion;
  if(in.fail())
    throw StringError("Model failed to parse name or version. Is this a valid model file? You probably specified the wrong file.");

  checkNameValid(name);

  if(modelVersion < 0)
    throw StringError("This neural net has an invalid version, you probably specified the wrong file. Supposed model version: " + Global::intToString(modelVersion));
  if(modelVersion < 3)
    throw StringError("This neural net is from an extremely old version of KataGo and is no longer supported by the engine. Model version: " + Global::intToString(modelVersion));
  if(modelVersion > NNModelVersion::latestModelVersionImplemented)
    throw StringError("This neural net requires a newer KataGo version. Obtain a newer KataGo at https://github.com/lightvector/KataGo. Model version: " + Global::intToString(modelVersion));

  in >> numInputChannels;
  if(in.fail())
    throw StringError(name + ": model failed to parse numInputChannels");
  if(numInputChannels <= 0)
    throw StringError(name + ": model numInputChannels must be positive");

  in >> numInputGlobalChannels;
  if(in.fail())
    throw StringError(name + ": model failed to parse numInputGlobalChannels");
  if(numInputGlobalChannels <= 0)
    throw StringError(name + ": model numInputGlobalChannels must be positive");

  if(modelVersion >= 13) {
    in >> postProcessParams.tdScoreMultiplier;
    if(in.fail())
      throw StringError(name + ": model failed to parse tdScoreMultiplier");
    if(!(postProcessParams.tdScoreMultiplier > 0) || !isfinite(postProcessParams.tdScoreMultiplier))
      throw StringError(name + ": model tdScoreMultiplier must be positive");
    in >> postProcessParams.scoreMeanMultiplier;
    if(in.fail())
      throw StringError(name + ": model failed to parse scoreMeanMultiplier");
    if(!(postProcessParams.scoreMeanMultiplier > 0) || !isfinite(postProcessParams.scoreMeanMultiplier))
      throw StringError(name + ": model scoreMeanMultiplier must be positive");
    in >> postProcessParams.scoreStdevMultiplier;
    if(in.fail())
      throw StringError(name + ": model failed to parse scoreStdevMultiplier");
    if(!(postProcessParams.scoreStdevMultiplier > 0) || !isfinite(postProcessParams.scoreStdevMultiplier))
      throw StringError(name + ": model scoreStdevMultiplier must be positive");
    in >> postProcessParams.leadMultiplier;
    if(in.fail())
      throw StringError(name + ": model failed to parse leadMultiplier");
    if(!(postProcessParams.leadMultiplier > 0) || !isfinite(postProcessParams.leadMultiplier))
      throw StringError(name + ": model leadMultiplier must be positive");
    in >> postProcessParams.varianceTimeMultiplier;
    if(in.fail())
      throw StringError(name + ": model failed to parse varianceTimeMultiplier");
    if(!(postProcessParams.varianceTimeMultiplier > 0) || !isfinite(postProcessParams.varianceTimeMultiplier))
      throw StringError(name + ": model varianceTimeMultiplier must be positive");
    in >> postProcessParams.shorttermValueErrorMultiplier;
    if(in.fail())
      throw StringError(name + ": model failed to parse shorttermValueErrorMultiplier");
    if(!(postProcessParams.shorttermValueErrorMultiplier > 0) || !isfinite(postProcessParams.shorttermValueErrorMultiplier))
      throw StringError(name + ": model shorttermValueErrorMultiplier must be positive");
    in >> postProcessParams.shorttermScoreErrorMultiplier;
    if(in.fail())
      throw StringError(name + ": model failed to parse shorttermScoreErrorMultiplier");
    if(!(postProcessParams.shorttermScoreErrorMultiplier > 0) || !isfinite(postProcessParams.shorttermScoreErrorMultiplier))
      throw StringError(name + ": model shorttermScoreErrorMultiplier must be positive");
  }
  else {
    postProcessParams = ModelPostProcessParams();
  }

  if(modelVersion >= 15) {
    in >> metaEncoderVersion;
    if(in.fail())
      throw StringError(name + ": model failed to parse metaEncoderVersion");
    if(metaEncoderVersion < 0)
      throw StringError(name + ": model metaEncoderVersion unexpected value: " + Global::intToString(metaEncoderVersion));
    if(metaEncoderVersion > 1)
      throw StringError(
        name + ": model metaEncoderVersion not implemented, you may need a newer KataGo version, value was: " +
        Global::intToString(metaEncoderVersion)
      );
    numInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaEncoderVersion);
    if(metaEncoderVersion > 0 && numInputMetaChannels != SGFMetadata::METADATA_INPUT_NUM_CHANNELS) {
      throw StringError(
        name + Global::strprintf(
          ": numInputMetaChannels (%d) != METADATA_INPUT_NUM_CHANNELS (%d)",
          numInputMetaChannels,
          SGFMetadata::METADATA_INPUT_NUM_CHANNELS));
    }

    //Whether the model expects pass-alive area features computed as if suicide were always legal.
    int preferPassAliveInt = 0;
    in >> preferPassAliveInt;
    if(preferPassAliveInt == 0)
      preferPassAliveUnderSuicideRules = false;
    else if(preferPassAliveInt == 1)
      preferPassAliveUnderSuicideRules = true;
    else
      throw StringError(name + ": model preferPassAliveUnderSuicideRules unexpected value: " + Global::intToString(preferPassAliveInt));
    if(in.fail())
      throw StringError(name + ": model failed to parse preferPassAliveUnderSuicideRules");

    //Whether the model expects territory scoring with no seki tax to exclude points adjacent to atari (rules v3).
    int preferExcludeTerritoryAdjAtariInt = 0;
    in >> preferExcludeTerritoryAdjAtariInt;
    if(preferExcludeTerritoryAdjAtariInt == 0)
      preferExcludeTerritoryAdjacentToAtari = false;
    else if(preferExcludeTerritoryAdjAtariInt == 1)
      preferExcludeTerritoryAdjacentToAtari = true;
    else
      throw StringError(name + ": model preferExcludeTerritoryAdjacentToAtari unexpected value: " + Global::intToString(preferExcludeTerritoryAdjAtariInt));
    if(in.fail())
      throw StringError(name + ": model failed to parse preferExcludeTerritoryAdjacentToAtari");

    //Spare slots for future model options. Claiming one means updating everything else that has to
    //carry the option alongside the model: export_model_pytorch.py writes this same slot layout,
    //and the ONNX metadata block needs a matching required "katago." key in onnxmodelbuilder.cpp
    //plus a row in docs/ONNX_Model_Files.md. A .onnx model has no header to parse, so an option
    //left out of that block reads as its default instead of failing the way a spare slot does here.
    int unused = 0;
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported model option D: " + Global::intToString(unused));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported model option E: " + Global::intToString(unused));
    in >> unused;
    if(unused != 0) throw StringError(name + ": unknown/unsupported model option F: " + Global::intToString(unused));
    //KataGame fork (abscls-shfz.51): option G is the mark of a trained lead (ModelDesc::modelMarksLeadTrained). The ONNX
    //metadata does not carry it yet (GAMES.md, abscls-bd7), so a .onnx model reads as 0, the file does not say.
    in >> unused;
    if(unused != 0 && unused != 1)
      throw StringError(name + ": unknown/unsupported model option G: " + Global::intToString(unused));
    modelMarksLeadTrained = unused == 1;
    //Enclosure fork: option H holds the model's game (design 07 of the engine repository, "The model file's game"). The
    //ONNX metadata does not carry it yet (GAMES.md), so a .onnx model is not checked.
    string modelGame;
    in >> modelGame;
    if(in.fail())
      throw StringError(name + ": model failed to parse unused params");
    checkModelGame(name, modelGame);
  }
  else {
    metaEncoderVersion = 0;
    numInputMetaChannels = 0;
    preferPassAliveUnderSuicideRules = false;
    preferExcludeTerritoryAdjacentToAtari = false;
    modelMarksLeadTrained = false;
    //Enclosure fork: a model of this version has no option H, so it is Enclosure's.
    checkModelGame(name, "0");
  }

  trunk = TrunkDesc(in, modelVersion, binaryFloats, metaEncoderVersion);
  policyHead = PolicyHeadDesc(in, modelVersion, binaryFloats);
  valueHead = ValueHeadDesc(in, modelVersion, binaryFloats);

  numPolicyChannels = policyHead.policyOutChannels;
  numValueChannels = valueHead.v3Mul.outChannels;
  numScoreValueChannels = valueHead.sv3Mul.outChannels;
  numOwnershipChannels = valueHead.vOwnershipConv.outChannels;

  if(in.fail())
    throw StringError(name + ": model desc istream fail after parsing model");

  if(numInputChannels != trunk.initialConv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": numInputChannels (%d) != trunk.initialConv.inChannels (%d)",
               numInputChannels,
               trunk.initialConv.inChannels));
  if(numInputGlobalChannels != trunk.initialMatMul.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": numInputChannels (%d) != trunk.initialMatMul.inChannels (%d)",
               numInputGlobalChannels,
               trunk.initialMatMul.inChannels));

  if(trunk.trunkNumChannels != policyHead.p1Conv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": trunk.trunkNumChannels (%d) != policyHead.p1Conv.inChannels (%d)",
               trunk.trunkNumChannels,
               policyHead.p1Conv.inChannels));
  if(trunk.trunkNumChannels != policyHead.g1Conv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": trunk.trunkNumChannels (%d) != policyHead.g1Conv.inChannels (%d)",
               trunk.trunkNumChannels,
               policyHead.g1Conv.inChannels));
  if(trunk.trunkNumChannels != valueHead.v1Conv.inChannels)
    throw StringError(
      name + Global::strprintf(
               ": trunk.trunkNumChannels (%d) != valueHead.v1Conv.inChannels (%d)",
               trunk.trunkNumChannels,
               valueHead.v1Conv.inChannels));
}

ModelDesc::~ModelDesc() {}

ModelDesc::ModelDesc(ModelDesc&& other) {
  *this = std::move(other);
}

ModelDesc& ModelDesc::operator=(ModelDesc&& other) {
  name = std::move(other.name);
  sha256 = std::move(other.sha256);
  modelVersion = other.modelVersion;
  numInputChannels = other.numInputChannels;
  numInputGlobalChannels = other.numInputGlobalChannels;
  numInputMetaChannels = other.numInputMetaChannels;
  numPolicyChannels = other.numPolicyChannels;
  numValueChannels = other.numValueChannels;
  numScoreValueChannels = other.numScoreValueChannels;
  numOwnershipChannels = other.numOwnershipChannels;
  metaEncoderVersion = other.metaEncoderVersion;
  preferPassAliveUnderSuicideRules = other.preferPassAliveUnderSuicideRules;
  preferExcludeTerritoryAdjacentToAtari = other.preferExcludeTerritoryAdjacentToAtari;
  modelMarksLeadTrained = other.modelMarksLeadTrained;
  postProcessParams = other.postProcessParams;
  archSummary = other.archSummary;
  trunk = std::move(other.trunk);
  policyHead = std::move(other.policyHead);
  valueHead = std::move(other.valueHead);
  return *this;
}

void ModelDesc::iterConvLayers(const std::function<void(const ConvLayerDesc& desc)>& f) const {
  trunk.iterConvLayers(f);
  policyHead.iterConvLayers(f);
  valueHead.iterConvLayers(f);
}

int ModelDesc::maxConvChannels(int convXSize, int convYSize) const {
  int c = 0;
  auto f = [&c,convXSize,convYSize](const ConvLayerDesc& desc) noexcept {
    if(desc.convXSize == convXSize && desc.convYSize == convYSize) {
      if(desc.inChannels > c)
        c = desc.inChannels;
      if(desc.outChannels > c)
        c = desc.outChannels;
    }
  };
  iterConvLayers(f);
  return c;
}

double ModelDesc::getTrunkSpatialConvDepth() const {
  if(archSummary.present)
    return archSummary.trunkSpatialConvDepth;
  return trunk.getSpatialConvDepth();
}

int64_t ModelDesc::getNumParameters() const {
  if(archSummary.present)
    return archSummary.numParameters;
  return trunk.getNumParameters() + policyHead.getNumParameters() + valueHead.getNumParameters();
}

bool ModelDesc::hasAnyNestedBottleneckBlocks() const {
  if(archSummary.present)
    return archSummary.hasAnyNestedBottleneckBlocks;
  for(size_t i = 0; i < trunk.blocks.size(); i++) {
    if(trunk.blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND)
      return true;
  }
  return false;
}

string ModelDesc::getShortInfoString() const {
  bool isTransformer = hasAnyTransformerBlocks();
  bool isNbt = hasAnyNestedBottleneckBlocks();
  string kind;
  if(isNbt)
    kind = isTransformer ? "nbt transformer" : "nbt convnet";
  else
    kind = isTransformer ? "transformer" : "convnet";
  return kind + ", " + Global::int64ToString(getNumParameters()) + " params";
}

void ModelDesc::transformToReduceActivations() {
  trunk.transformToReduceActivations();
  policyHead.transformToReduceActivations();
  valueHead.transformToReduceActivations();
}

static bool blocksContainTransformerRecursive(const std::vector<std::pair<int, unique_ptr_void>>& blocks) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(isTransformerBlockKind(blocks[i].first))  //KataGame fork (2026-11-03): the patch block too (desc.h)
      return true;
    if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      NestedBottleneckResidualBlockDesc* desc = (NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      if(blocksContainTransformerRecursive(desc->blocks))
        return true;
    }
  }
  return false;
}

bool NestedBottleneckResidualBlockDesc::hasAnyTransformerBlocks() const {
  return blocksContainTransformerRecursive(blocks);
}
bool TrunkDesc::hasAnyTransformerBlocks() const {
  return blocksContainTransformerRecursive(blocks);
}
bool ModelDesc::hasAnyTransformerBlocks() const {
  if(archSummary.present)
    return archSummary.hasAnyTransformerBlocks;
  return trunk.hasAnyTransformerBlocks();
}

bool ModelDesc::applyScale8ToReduceActivations() {
  // Scale8 scales the entire net's activations by 1/8 and compensates with MISH_SCALE8.
  // This is unsafe when:
  // - Non-standard trunk norm (RMSNorm is scale-invariant, so it would undo the 1/8 scaling)
  // - SiLU activation anywhere (no SiLU_SCALE8 variant exists)
  // - Any transformer blocks (their internal RMSNorm would undo the scaling)
  if(trunk.trunkNormKind != TRUNK_NORM_KIND_STANDARD)
    return false;
  if(trunk.trunkTipActivation.activation == ACTIVATION_SILU)
    return false;
  if(blocksContainTransformerRecursive(trunk.blocks))
    return false;

  trunk.applyScale8ToReduceActivations();
  policyHead.applyScale8ToReduceActivations();
  valueHead.applyScale8ToReduceActivations();

  postProcessParams.outputScaleMultiplier *= 8.0f;
  return true;
}

void ModelDesc::releaseWeights() {
  trunk.releaseWeights();
  policyHead.releaseWeights();
  valueHead.releaseWeights();
}

struct NonCopyingStreamBuf : public std::streambuf
{
  NonCopyingStreamBuf(string& str) {
    char* s = &str[0];
    size_t n = str.size();
    setg(s, s, s + n);
  }
};

#ifdef MODEL_FROM_MEMORY
//Enclosure fork (the WebAssembly build, games/enclosure/wasm): models embedded in the module, opened by the name "memory:NAME":
//bytes in memory, or a reader of bytes held elsewhere (the GPU module's page).
struct InMemoryModel {
  const char* data = nullptr;
  size_t len = 0;
  std::function<size_t(size_t, char*, size_t)> read;
};
static std::map<string, InMemoryModel>& inMemoryModels() {
  static std::map<string, InMemoryModel> models;
  return models;
}
void ModelDesc::registerInMemoryModel(const string& name, const char* data, size_t len) {
  InMemoryModel& m = inMemoryModels()[name];
  m.data = data;
  m.len = len;
  m.read = nullptr;
}
void ModelDesc::registerInMemoryModelReader(
  const string& name, size_t len, const std::function<size_t(size_t, char*, size_t)>& read
) {
  InMemoryModel& m = inMemoryModels()[name];
  m.data = nullptr;
  m.len = len;
  m.read = read;
}

//A model read through its reader, 64 KB at a time.
struct ReaderStreamBuf : public std::streambuf {
  std::function<size_t(size_t, char*, size_t)> read;
  size_t len, offset = 0;
  vector<char> chunk;
  ReaderStreamBuf(const std::function<size_t(size_t, char*, size_t)>& r, size_t n) : read(r), len(n), chunk(1 << 16) {}
  int_type underflow() override {
    if(gptr() < egptr())
      return traits_type::to_int_type(*gptr());
    if(offset >= len)
      return traits_type::eof();
    const size_t n = read(offset, chunk.data(), std::min(chunk.size(), len - offset));
    if(n == 0)
      return traits_type::eof();
    offset += n;
    setg(chunk.data(), chunk.data(), chunk.data() + n);
    return traits_type::to_int_type(*gptr());
  }
  //A seek from the reading position (readFloats skipping weights): nothing is fetched until the next read.
  pos_type seekoff(off_type off, std::ios_base::seekdir way, std::ios_base::openmode which) override {
    if(way != std::ios_base::cur || !(which & std::ios_base::in))
      return pos_type(off_type(-1));
    const off_type at = off_type(offset) - off_type(egptr() - gptr()) + off;
    if(at < 0 || size_t(at) > len)
      return pos_type(off_type(-1));
    offset = size_t(at);
    setg(chunk.data(), chunk.data(), chunk.data());
    return pos_type(at);
  }
};
#endif

void ModelDesc::loadFromFileMaybeGZipped(
  const string& fileName, ModelDesc& descBuf, const string& expectedSha256, bool reduceActivations, bool shapesOnly
) {
  auto parse = [&](std::istream& in, const string& sha256, bool binaryFloats) {
    in.iword(shapesOnlyIndex()) = shapesOnly ? 1 : 0;
    descBuf = ModelDesc(in, sha256, binaryFloats);
  };
#ifdef MODEL_FROM_MEMORY
  if(Global::isPrefix(fileName, "memory:")) {
    auto it = inMemoryModels().find(fileName.substr(7));
    if(it == inMemoryModels().end())
      throw StringError("No in-memory model named " + fileName);
    const InMemoryModel& m = it->second;
    if(m.read) {
      ReaderStreamBuf streamBuf(m.read, m.len);
      std::istream in(&streamBuf);
      parse(in, "in-memory:" + fileName.substr(7), true);
      return;
    }
    //An uncompressed binary model (.bin), read where it lies: a copy would double the module's memory for a moment.
    struct MemoryStreamBuf : public std::streambuf {
      MemoryStreamBuf(const char* data, size_t len) {
        char* s = const_cast<char*>(data);  //read only: the get area is never written
        setg(s, s, s + len);
      }
    } streamBuf(m.data, m.len);
    std::istream in(&streamBuf);
    parse(in, "in-memory:" + fileName.substr(7), true);
    return;
  }
#endif
  try {
    string lower = Global::toLower(fileName);
    if(Global::isSuffix(lower,".onnx") || Global::isSuffix(lower,".onnx.gz"))
      throw StringError(
        "Only the TensorRT and ONNX backends can load .onnx model files, KataGo normally requires a .bin.gz model."
      );
    //Read model file with no compression if it's directly named .txt or .bin
    if(Global::isSuffix(lower,".txt")) {
      bool binaryFloats = false;
      string uncompressed;
      string sha256Buf;
      FileUtils::loadFileIntoString(fileName,expectedSha256,uncompressed,&sha256Buf);
      NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
      std::istream uncompressedIn(&uncompressedStreamBuf);
      parse(uncompressedIn,sha256Buf,binaryFloats);
    }
    else if(Global::isSuffix(lower,".bin")) {
      bool binaryFloats = true;
      string uncompressed;
      string sha256Buf;
      FileUtils::loadFileIntoString(fileName,expectedSha256,uncompressed,&sha256Buf);
      NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
      std::istream uncompressedIn(&uncompressedStreamBuf);
      parse(uncompressedIn,sha256Buf,binaryFloats);
    }
    else if(Global::isSuffix(lower,".txt.gz") || Global::isSuffix(lower,".bin.gz") || Global::isSuffix(lower,".gz")) {
      string uncompressed;
      string sha256Buf;
      FileUtils::uncompressAndLoadFileIntoString(fileName,expectedSha256,uncompressed,&sha256Buf);

      bool binaryFloats = !Global::isSuffix(lower,".txt.gz");
      try {
        //Now, initialize an istream to read from the string
        NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
        std::istream uncompressedIn(&uncompressedStreamBuf);
        //And read in the model desc
        parse(uncompressedIn,sha256Buf,binaryFloats);
      }
      catch(const StringError& e) {
        //On failure, try again to read as a .txt.gz file if the extension was ambiguous
        bool tryAgain = binaryFloats && !Global::isSuffix(lower,".bin.gz");
        if(!tryAgain)
          throw;
        else {
          binaryFloats = false;
          try {
            NonCopyingStreamBuf uncompressedStreamBuf(uncompressed);
            std::istream uncompressedIn(&uncompressedStreamBuf);
            parse(uncompressedIn,sha256Buf,binaryFloats);
          }
          catch(const StringError& e2) {
            throw StringError(string("Could neither parse .gz model as .txt.gz model nor as .bin.gz model, errors were:\n") + e2.what() + "\n" + e.what());
          }
        }
      }
    }
    else {
      throw StringError("Model file should end with .txt, .bin, .txt.gz, .bin.gz, or possibly just .gz. (If it doesn't have one of these extensions already, it's probably the wrong file, renaming will probably NOT help).");
    }

    if(reduceActivations)
      descBuf.transformToReduceActivations();
  }
  catch(const StringError& e) {
    throw StringError("Error loading or parsing model file " + fileName + ": " + e.what());
  }
}


Rules ModelDesc::getSupportedRules(const Rules& desiredRules, bool& supported) const {
  Rules rules = desiredRules;
  supported = true;
  if(modelVersion <= 6) {
    if(rules.koRule == Rules::KO_SIMPLE || rules.koRule == Rules::KO_SPIGHT) {
      rules.koRule = Rules::KO_SITUATIONAL;
      supported = false;
    }
    if(rules.scoringRule == Rules::SCORING_TERRITORY) {
      rules.scoringRule = Rules::SCORING_AREA;
      supported = false;
    }
    if(rules.taxRule != Rules::TAX_NONE) {
      rules.taxRule = Rules::TAX_NONE;
      supported = false;
    }
    if(rules.hasButton) {
      rules.hasButton = false;
      supported = false;
    }
  }
  else {
    if(rules.koRule == Rules::KO_SPIGHT) {
      rules.koRule = Rules::KO_SITUATIONAL;
      supported = false;
    }
    if(rules.hasButton && rules.scoringRule != Rules::SCORING_AREA) {
      rules.hasButton = false;
      supported = false;
    }
  }

  return rules;
}
