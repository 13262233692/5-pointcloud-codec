package autoencoder

import (
	"encoding/json"
	"math"
	"os"
)

const (
	InputDim  = 10
	HiddenDim = 32
	LatentDim = 8
)

type SparseKernel struct {
	Weights [][]float64 `json:"weights"`
	Bias    []float64   `json:"bias"`
	Indices []int       `json:"indices"`
	InDim   int         `json:"in_dim"`
	OutDim  int         `json:"out_dim"`
}

type AutoEncoder struct {
	EncKernels []SparseKernel `json:"enc_kernels"`
	DecKernels []SparseKernel `json:"dec_kernels"`
	EncBiases  [][]float64    `json:"enc_biases"`
	DecBiases  [][]float64    `json:"dec_biases"`
}

func New() *AutoEncoder {
	ae := &AutoEncoder{
		EncKernels: make([]SparseKernel, 3),
		DecKernels: make([]SparseKernel, 3),
		EncBiases:  make([][]float64, 3),
		DecBiases:  make([][]float64, 3),
	}

	dims := [4]int{InputDim, HiddenDim, HiddenDim, LatentDim}
	for i := 0; i < 3; i++ {
		ae.EncKernels[i] = newSparseKernel(dims[i], dims[i+1], 0.3)
		ae.EncBiases[i] = make([]float64, dims[i+1])
	}

	decDims := [4]int{LatentDim, HiddenDim, HiddenDim, InputDim}
	for i := 0; i < 3; i++ {
		ae.DecKernels[i] = newSparseKernel(decDims[i], decDims[i+1], 0.3)
		ae.DecBiases[i] = make([]float64, decDims[i+1])
	}

	return ae
}

func newSparseKernel(inDim, outDim int, sparsity float64) SparseKernel {
	size := inDim * outDim
	numNonZero := int(float64(size) * sparsity)
	if numNonZero < outDim {
		numNonZero = outDim
	}

	weights := make([][]float64, outDim)
	indices := make([]int, 0, numNonZero)

	for o := 0; o < outDim; o++ {
		weights[o] = make([]float64, inDim)
		connected := int(float64(inDim) * sparsity)
		if connected < 1 {
			connected = 1
		}

		count := 0
		for i := 0; i < inDim && count < connected; i++ {
			if float64(i%inDim) < float64(inDim)*sparsity || count == 0 {
				w := (randFloat() - 0.5) * 2.0 / math.Sqrt(float64(inDim))
				weights[o][i] = w
				indices = append(indices, o*inDim+i)
				count++
			}
		}
	}

	return SparseKernel{
		Weights: weights,
		Bias:    make([]float64, outDim),
		Indices: indices,
		InDim:   inDim,
		OutDim:  outDim,
	}
}

func randFloat() float64 {
	x := int64(1)
	for i := 0; i < 16; i++ {
		x = (x*1103515245 + 12345) & 0x7fffffff
	}
	return float64(x%10000) / 10000.0
}

func sparseForward(kernel SparseKernel, input []float64, bias []float64) []float64 {
	output := make([]float64, kernel.OutDim)
	for o := 0; o < kernel.OutDim; o++ {
		sum := bias[o]
		for i := 0; i < kernel.InDim; i++ {
			sum += kernel.Weights[o][i] * input[i]
		}
		output[o] = sum
	}
	return output
}

func relu(x float64) float64 {
	if x > 0 {
		return x
	}
	return 0
}

func applyRelu(vec []float64) []float64 {
	out := make([]float64, len(vec))
	for i, v := range vec {
		out[i] = relu(v)
	}
	return out
}

func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func applySigmoid(vec []float64) []float64 {
	out := make([]float64, len(vec))
	for i, v := range vec {
		out[i] = sigmoid(v)
	}
	return out
}

func (ae *AutoEncoder) Encode(features []float64) []float64 {
	if len(features) < InputDim {
		padded := make([]float64, InputDim)
		copy(padded, features)
		features = padded
	}
	features = features[:InputDim]

	h1 := sparseForward(ae.EncKernels[0], features, ae.EncBiases[0])
	h1 = applyRelu(h1)

	h2 := sparseForward(ae.EncKernels[1], h1, ae.EncBiases[1])
	h2 = applyRelu(h2)

	latent := sparseForward(ae.EncKernels[2], h2, ae.EncBiases[2])
	latent = applySigmoid(latent)

	return latent
}

func (ae *AutoEncoder) Decode(latent []float64) []float64 {
	if len(latent) < LatentDim {
		padded := make([]float64, LatentDim)
		copy(padded, latent)
		latent = padded
	}
	latent = latent[:LatentDim]

	h1 := sparseForward(ae.DecKernels[0], latent, ae.DecBiases[0])
	h1 = applyRelu(h1)

	h2 := sparseForward(ae.DecKernels[1], h1, ae.DecBiases[1])
	h2 = applyRelu(h2)

	output := sparseForward(ae.DecKernels[2], h2, ae.DecBiases[2])
	return output
}

func (ae *AutoEncoder) LoadWeights(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, ae)
}

func (ae *AutoEncoder) SaveWeights(path string) error {
	data, err := json.MarshalIndent(ae, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

func (ae *AutoEncoder) EncodeBatch(features [][]float64) [][]float64 {
	latents := make([][]float64, len(features))
	for i, f := range features {
		latents[i] = ae.Encode(f)
	}
	return latents
}

func (ae *AutoEncoder) DecodeBatch(latents [][]float64) [][]float64 {
	outputs := make([][]float64, len(latents))
	for i, l := range latents {
		outputs[i] = ae.Decode(l)
	}
	return outputs
}
