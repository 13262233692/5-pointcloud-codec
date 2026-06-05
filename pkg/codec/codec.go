package codec

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/pointcloud-codec/pkg/autoencoder"
	"github.com/pointcloud-codec/pkg/octree"
	"github.com/pointcloud-codec/pkg/pointcloud"
)

type BitstreamHeader struct {
	Magic       uint32
	Version     uint32
	OctreeDepth uint32
	VoxelCount  uint32
	PointCount  uint32
	BoundsMinX  float64
	BoundsMinY  float64
	BoundsMinZ  float64
	VoxelSize   float64
	LatentDim   uint32
	QuantStep   float64
}

type EncodedVoxel struct {
	IndexX, IndexY, IndexZ uint32
	LatentCodes            []uint8
	PointCount             uint32
}

type Bitstream struct {
	Header  BitstreamHeader
	Voxels  []EncodedVoxel
	Encoded []byte
}

const (
	MagicNumber    = 0x50434F44
	CurrentVersion = 1
	HeaderSize     = 64
	MaxVoxelCount  = 5000000
)

func Encode(pc *pointcloud.PointCloud, depth int, quantStep float64, ae *autoencoder.AutoEncoder) (*Bitstream, error) {
	ot := octree.NewOctree(pc, depth)
	voxelFeatures := ot.GetVoxelFeatures()

	header := BitstreamHeader{
		Magic:       MagicNumber,
		Version:     CurrentVersion,
		OctreeDepth: uint32(depth),
		VoxelCount:  uint32(len(ot.Voxels)),
		PointCount:  uint32(pc.Size()),
		BoundsMinX:  ot.BoundsMin[0],
		BoundsMinY:  ot.BoundsMin[1],
		BoundsMinZ:  ot.BoundsMin[2],
		VoxelSize:   ot.VoxelSize,
		LatentDim:   autoencoder.LatentDim,
		QuantStep:   quantStep,
	}

	encodedVoxels := make([]EncodedVoxel, len(voxelFeatures))
	for i, vf := range voxelFeatures {
		featureVec := []float64{
			vf.CentroidX, vf.CentroidY, vf.CentroidZ,
			vf.R, vf.G, vf.B,
			float64(vf.PointCount),
			vf.VarianceX, vf.VarianceY, vf.VarianceZ,
		}

		latent := ae.Encode(featureVec)
		quantized := quantize(latent, quantStep)

		encodedVoxels[i] = EncodedVoxel{
			IndexX:      vf.Index.X,
			IndexY:      vf.Index.Y,
			IndexZ:      vf.Index.Z,
			LatentCodes: quantized,
			PointCount:  uint32(vf.PointCount),
		}
	}

	encoded := serializeBitstream(header, encodedVoxels)

	return &Bitstream{
		Header:  header,
		Voxels:  encodedVoxels,
		Encoded: encoded,
	}, nil
}

func quantize(latent []float64, step float64) []uint8 {
	quantized := make([]uint8, len(latent))
	for i, v := range latent {
		q := int(math.Round(v / step))
		if q < 0 {
			q = 0
		}
		if q > 255 {
			q = 255
		}
		quantized[i] = uint8(q)
	}
	return quantized
}

func dequantize(quantized []uint8, step float64) []float64 {
	latent := make([]float64, len(quantized))
	for i, q := range quantized {
		latent[i] = float64(q) * step
	}
	return latent
}

func serializeBitstream(header BitstreamHeader, voxels []EncodedVoxel) []byte {
	dataSize := HeaderSize
	for _, v := range voxels {
		dataSize += 16 + len(v.LatentCodes)
	}

	buf := make([]byte, HeaderSize, dataSize)

	binary.BigEndian.PutUint32(buf[0:4], header.Magic)
	binary.BigEndian.PutUint32(buf[4:8], header.Version)
	binary.BigEndian.PutUint32(buf[8:12], header.OctreeDepth)
	binary.BigEndian.PutUint32(buf[12:16], header.VoxelCount)
	binary.BigEndian.PutUint32(buf[16:20], header.PointCount)
	putFloat64BE(buf[20:28], header.BoundsMinX)
	putFloat64BE(buf[28:36], header.BoundsMinY)
	putFloat64BE(buf[36:44], header.BoundsMinZ)
	putFloat64BE(buf[44:52], header.VoxelSize)
	binary.BigEndian.PutUint32(buf[52:56], header.LatentDim)
	putFloat64BE(buf[56:64], header.QuantStep)

	for _, v := range voxels {
		voxelBuf := make([]byte, 16+len(v.LatentCodes))
		binary.BigEndian.PutUint32(voxelBuf[0:4], v.IndexX)
		binary.BigEndian.PutUint32(voxelBuf[4:8], v.IndexY)
		binary.BigEndian.PutUint32(voxelBuf[8:12], v.IndexZ)
		binary.BigEndian.PutUint32(voxelBuf[12:16], v.PointCount)
		copy(voxelBuf[16:], v.LatentCodes)
		buf = append(buf, voxelBuf...)
	}

	return buf
}

func putFloat64BE(buf []byte, v float64) {
	binary.BigEndian.PutUint64(buf, math.Float64bits(v))
}

func readFloat64BE(buf []byte, offset int) float64 {
	return math.Float64frombits(binary.BigEndian.Uint64(buf[offset : offset+8]))
}

func Decode(bitstreamData []byte, ae *autoencoder.AutoEncoder) (*pointcloud.PointCloud, *BitstreamHeader, error) {
	if len(bitstreamData) < HeaderSize {
		return nil, nil, fmt.Errorf("bitstream too short: %d bytes", len(bitstreamData))
	}

	header := BitstreamHeader{
		Magic:       binary.BigEndian.Uint32(bitstreamData[0:4]),
		Version:     binary.BigEndian.Uint32(bitstreamData[4:8]),
		OctreeDepth: binary.BigEndian.Uint32(bitstreamData[8:12]),
		VoxelCount:  binary.BigEndian.Uint32(bitstreamData[12:16]),
		PointCount:  binary.BigEndian.Uint32(bitstreamData[16:20]),
		BoundsMinX:  readFloat64BE(bitstreamData, 20),
		BoundsMinY:  readFloat64BE(bitstreamData, 28),
		BoundsMinZ:  readFloat64BE(bitstreamData, 36),
		VoxelSize:   readFloat64BE(bitstreamData, 44),
		LatentDim:   binary.BigEndian.Uint32(bitstreamData[52:56]),
		QuantStep:   readFloat64BE(bitstreamData, 56),
	}

	if header.Magic != MagicNumber {
		return nil, nil, fmt.Errorf("invalid magic number: 0x%08X", header.Magic)
	}

	if header.VoxelCount > MaxVoxelCount {
		return nil, nil, fmt.Errorf("voxel count too large: %d", header.VoxelCount)
	}

	offset := HeaderSize
	points := make([]pointcloud.Point, 0, header.VoxelCount)

	for v := uint32(0); v < header.VoxelCount; v++ {
		if offset+16 > len(bitstreamData) {
			break
		}

		idxX := binary.BigEndian.Uint32(bitstreamData[offset : offset+4])
		idxY := binary.BigEndian.Uint32(bitstreamData[offset+4 : offset+8])
		idxZ := binary.BigEndian.Uint32(bitstreamData[offset+8 : offset+12])
		offset += 16

		latentDim := int(header.LatentDim)
		if latentDim <= 0 || latentDim > 256 {
			break
		}
		if offset+latentDim > len(bitstreamData) {
			break
		}

		quantized := make([]uint8, latentDim)
		copy(quantized, bitstreamData[offset:offset+latentDim])
		offset += latentDim

		latent := dequantize(quantized, header.QuantStep)
		decoded := ae.Decode(latent)

		px := header.BoundsMinX + float64(idxX)*header.VoxelSize + header.VoxelSize*0.5
		py := header.BoundsMinY + float64(idxY)*header.VoxelSize + header.VoxelSize*0.5
		pz := header.BoundsMinZ + float64(idxZ)*header.VoxelSize + header.VoxelSize*0.5

		r := clampUint8(decoded[3])
		g := clampUint8(decoded[4])
		b := clampUint8(decoded[5])

		pt := pointcloud.Point{
			X: px,
			Y: py,
			Z: pz,
			R: r,
			G: g,
			B: b,
		}

		points = append(points, pt)
	}

	return pointcloud.NewPointCloud(points), &header, nil
}

func clampUint8(v float64) uint8 {
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return uint8(v)
}

func CompressionRatio(originalSize, compressedSize int64) float64 {
	if compressedSize == 0 {
		return 0
	}
	return float64(originalSize) / float64(compressedSize)
}
