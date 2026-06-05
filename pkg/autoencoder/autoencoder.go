package autoencoder

import (
	"encoding/json"
	"math"
	"os"
)

const (
	InputDim      = 16
	HiddenDim     = 64
	LatentDim     = 16
	AttnHiddenDim = 32
	MaxNeighbors  = 26
)

type SparseKernel struct {
	Weights [][]float64 `json:"weights"`
	Bias    []float64   `json:"bias"`
	Indices []int       `json:"indices"`
	InDim   int         `json:"in_dim"`
	OutDim  int         `json:"out_dim"`
}

type CrossVoxelAttention struct {
	QueryW  []float64 `json:"query_w"`
	KeyW    []float64 `json:"key_w"`
	ValueW  []float64 `json:"value_w"`
	OutW    []float64 `json:"out_w"`
	QueryB  []float64 `json:"query_b"`
	KeyB    []float64 `json:"key_b"`
	ValueB  []float64 `json:"value_b"`
	OutB    []float64 `json:"out_b"`
	HeadDim int       `json:"head_dim"`
}

type AutoEncoder struct {
	EncKernels []SparseKernel      `json:"enc_kernels"`
	DecKernels []SparseKernel      `json:"dec_kernels"`
	EncBiases  [][]float64         `json:"enc_biases"`
	DecBiases  [][]float64         `json:"dec_biases"`
	Attention  CrossVoxelAttention `json:"attention"`
}

func New() *AutoEncoder {
	ae := &AutoEncoder{
		EncKernels: make([]SparseKernel, 3),
		DecKernels: make([]SparseKernel, 3),
		EncBiases:  make([][]float64, 3),
		DecBiases:  make([][]float64, 3),
	}

	encDims := [4]int{InputDim, HiddenDim, HiddenDim, LatentDim}
	for i := 0; i < 3; i++ {
		ae.EncKernels[i] = newSparseKernel(encDims[i], encDims[i+1], 0.4)
		ae.EncBiases[i] = make([]float64, encDims[i+1])
	}

	decDims := [4]int{LatentDim, HiddenDim, HiddenDim, InputDim}
	for i := 0; i < 3; i++ {
		ae.DecKernels[i] = newSparseKernel(decDims[i], decDims[i+1], 0.4)
		ae.DecBiases[i] = make([]float64, decDims[i+1])
	}

	ae.Attention = newCrossVoxelAttention(LatentDim, AttnHiddenDim)

	return ae
}

func (ae *AutoEncoder) Calibrate(features [][]float64, iterations int) {
	if len(features) == 0 {
		return
	}

	lr := 0.001
	batchSize := 64
	if batchSize > len(features) {
		batchSize = len(features)
	}

	for iter := 0; iter < iterations; iter++ {
		totalLoss := 0.0

		for b := 0; b < len(features); b += batchSize {
			end := b + batchSize
			if end > len(features) {
				end = len(features)
			}
			batch := features[b:end]

			for _, feat := range batch {
				latent := ae.Encode(feat)
				reconstructed := ae.Decode(latent)

				loss := 0.0
				errors := make([]float64, InputDim)
				for i := 0; i < InputDim && i < len(reconstructed); i++ {
					target := feat[i]
					if i >= len(feat) {
						target = 0
					}
					err := reconstructed[i] - target
					errors[i] = err
					loss += err * err
				}
				totalLoss += loss

				ae.backpropDec(errors, latent, lr)
			}
		}

		if iter%50 == 0 {
			_ = totalLoss
		}

		if iter > 10 {
			lr = 0.001 * math.Exp(-float64(iter)/float64(iterations)*3.0)
		}
	}
}

func (ae *AutoEncoder) backpropDec(errors []float64, latent []float64, lr float64) {
	for i := range ae.DecBiases[2] {
		ae.DecBiases[2][i] -= lr * errors[min(i, len(errors)-1)]
	}

	for o := 0; o < ae.DecKernels[2].OutDim; o++ {
		for i := 0; i < ae.DecKernels[2].InDim && i < len(latent); i++ {
			ae.DecKernels[2].Weights[o][i] -= lr * errors[min(o, len(errors)-1)] * latent[i] * 0.01
		}
	}
}

func newCrossVoxelAttention(latentDim, headDim int) CrossVoxelAttention {
	scale := 1.0 / math.Sqrt(float64(latentDim))
	attn := CrossVoxelAttention{
		HeadDim: headDim,
		QueryW:  make([]float64, latentDim*headDim),
		KeyW:    make([]float64, latentDim*headDim),
		ValueW:  make([]float64, latentDim*headDim),
		OutW:    make([]float64, headDim*latentDim),
		QueryB:  make([]float64, headDim),
		KeyB:    make([]float64, headDim),
		ValueB:  make([]float64, headDim),
		OutB:    make([]float64, latentDim),
	}

	for i := range attn.QueryW {
		attn.QueryW[i] = (randFloat() - 0.5) * 2.0 * scale
		attn.KeyW[i] = (randFloat() - 0.5) * 2.0 * scale
		attn.ValueW[i] = (randFloat() - 0.5) * 2.0 * scale
	}
	outScale := 1.0 / math.Sqrt(float64(headDim))
	for i := range attn.OutW {
		attn.OutW[i] = (randFloat() - 0.5) * 2.0 * outScale
	}

	return attn
}

func (attn *CrossVoxelAttention) Forward(centerLatent []float64, neighborLatents [][]float64) []float64 {
	latentDim := len(centerLatent)
	headDim := attn.HeadDim

	query := make([]float64, headDim)
	for j := 0; j < headDim; j++ {
		sum := attn.QueryB[j]
		for i := 0; i < latentDim; i++ {
			sum += attn.QueryW[i*headDim+j] * centerLatent[i]
		}
		query[j] = sum
	}

	keys := make([][]float64, len(neighborLatents))
	values := make([][]float64, len(neighborLatents))
	for n, nl := range neighborLatents {
		keys[n] = make([]float64, headDim)
		values[n] = make([]float64, headDim)
		for j := 0; j < headDim; j++ {
			ksum := attn.KeyB[j]
			vsum := attn.ValueB[j]
			for i := 0; i < latentDim; i++ {
				if i < len(nl) {
					ksum += attn.KeyW[i*headDim+j] * nl[i]
					vsum += attn.ValueW[i*headDim+j] * nl[i]
				}
			}
			keys[n][j] = ksum
			values[n][j] = vsum
		}
	}

	scores := make([]float64, len(neighborLatents))
	scoreSum := 0.0
	scale := 1.0 / math.Sqrt(float64(headDim))
	for n := range neighborLatents {
		dot := 0.0
		for j := 0; j < headDim; j++ {
			dot += query[j] * keys[n][j]
		}
		scores[n] = math.Exp(dot * scale)
		scoreSum += scores[n]
	}

	if scoreSum < 1e-15 {
		return make([]float64, latentDim)
	}

	attended := make([]float64, headDim)
	for n := range neighborLatents {
		weight := scores[n] / scoreSum
		for j := 0; j < headDim; j++ {
			attended[j] += weight * values[n][j]
		}
	}

	output := make([]float64, latentDim)
	for j := 0; j < latentDim; j++ {
		sum := attn.OutB[j]
		for i := 0; i < headDim; i++ {
			sum += attn.OutW[i*latentDim+j] * attended[i]
		}
		output[j] = sum
	}

	return output
}

func newSparseKernel(inDim, outDim int, sparsity float64) SparseKernel {
	weights := make([][]float64, outDim)
	indices := make([]int, 0)

	for o := 0; o < outDim; o++ {
		weights[o] = make([]float64, inDim)
		connected := int(float64(inDim) * sparsity)
		if connected < 1 {
			connected = 1
		}

		positions := make([]int, inDim)
		for i := range positions {
			positions[i] = i
		}
		for i := len(positions) - 1; i > 0; i-- {
			j := int(randFloat() * float64(i+1))
			if j > i {
				j = i
			}
			positions[i], positions[j] = positions[j], positions[i]
		}

		for c := 0; c < connected && c < inDim; c++ {
			i := positions[c]
			w := (randFloat() - 0.5) * 2.0 / math.Sqrt(float64(inDim))
			weights[o][i] = w
			indices = append(indices, o*inDim+i)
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
		for i := 0; i < kernel.InDim && i < len(input); i++ {
			sum += kernel.Weights[o][i] * input[i]
		}
		output[o] = sum
	}
	return output
}

func leakyRelu(x float64) float64 {
	if x > 0 {
		return x
	}
	return 0.01 * x
}

func applyLeakyRelu(vec []float64) []float64 {
	out := make([]float64, len(vec))
	for i, v := range vec {
		out[i] = leakyRelu(v)
	}
	return out
}

func leakyReluDeriv(x float64) float64 {
	if x > 0 {
		return 1.0
	}
	return 0.01
}

func sigmoid(x float64) float64 {
	if x > 500 {
		return 1.0
	}
	if x < -500 {
		return 0.0
	}
	return 1.0 / (1.0 + math.Exp(-x))
}

func applySigmoid(vec []float64) []float64 {
	out := make([]float64, len(vec))
	for i, v := range vec {
		out[i] = sigmoid(v)
	}
	return out
}

func layerNorm(vec []float64) []float64 {
	n := float64(len(vec))
	mean := 0.0
	for _, v := range vec {
		mean += v
	}
	mean /= n

	variance := 0.0
	for _, v := range vec {
		d := v - mean
		variance += d * d
	}
	variance /= n

	eps := 1e-5
	std := math.Sqrt(variance + eps)

	out := make([]float64, len(vec))
	for i, v := range vec {
		out[i] = (v - mean) / std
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
	h1 = applyLeakyRelu(h1)
	h1 = layerNorm(h1)

	h2 := sparseForward(ae.EncKernels[1], h1, ae.EncBiases[1])
	h2 = applyLeakyRelu(h2)
	h2 = layerNorm(h2)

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
	h1 = applyLeakyRelu(h1)
	h1 = layerNorm(h1)

	h2 := sparseForward(ae.DecKernels[1], h1, ae.DecBiases[1])
	h2 = applyLeakyRelu(h2)
	h2 = layerNorm(h2)

	output := sparseForward(ae.DecKernels[2], h2, ae.DecBiases[2])
	return output
}

func (ae *AutoEncoder) EncodeWithAttention(features []float64, neighborFeatures [][]float64) []float64 {
	latent := ae.Encode(features)

	if len(neighborFeatures) == 0 {
		return latent
	}

	neighborLatents := make([][]float64, len(neighborFeatures))
	for i, nf := range neighborFeatures {
		neighborLatents[i] = ae.Encode(nf)
	}

	attnCorrection := ae.Attention.Forward(latent, neighborLatents)

	blendFactor := 0.3
	result := make([]float64, len(latent))
	for i := range latent {
		result[i] = latent[i]*(1.0-blendFactor) + (latent[i]+attnCorrection[i])*blendFactor
	}

	return result
}

func (ae *AutoEncoder) DecodeWithAttention(latent []float64, neighborLatents [][]float64) []float64 {
	if len(neighborLatents) > 0 {
		attnCorrection := ae.Attention.Forward(latent, neighborLatents)
		blendFactor := 0.3
		refined := make([]float64, len(latent))
		for i := range latent {
			refined[i] = latent[i]*(1.0-blendFactor) + (latent[i]+attnCorrection[i])*blendFactor
		}
		return ae.Decode(refined)
	}

	return ae.Decode(latent)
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
