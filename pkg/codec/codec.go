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
	CenterX     float64
	CenterY     float64
	CenterZ     float64
	ScaleX      float64
	ScaleY      float64
	ScaleZ      float64
	RotXX       float64
	RotXY       float64
	RotXZ       float64
	RotYX       float64
	RotYY       float64
	RotYZ       float64
	RotZX       float64
	RotZY       float64
	RotZZ       float64
}

type EncodedVoxel struct {
	IndexX, IndexY, IndexZ uint16
	OffsetQX, OffsetQY, OffsetQZ int8
	R, G, B                 uint8
}

type Bitstream struct {
	Header  BitstreamHeader
	Voxels  []EncodedVoxel
	Encoded []byte
}

const (
	MagicNumber       = 0x50434F44
	CurrentVersion    = 3
	HeaderSize        = 256
	MaxVoxelCount     = 5000000
	GeometryPrecision = 128
)

func quantizeOffset(offset float64, voxelSize float64) int8 {
	normalized := offset / voxelSize
	q := int(math.Round(normalized * GeometryPrecision))
	if q < -128 {
		return -128
	}
	if q > 127 {
		return 127
	}
	return int8(q)
}

func dequantizeOffset(q int8, voxelSize float64) float64 {
	return float64(q) / float64(GeometryPrecision) * voxelSize
}

func Encode(pc *pointcloud.PointCloud, depth int, quantStep float64, ae *autoencoder.AutoEncoder) (*Bitstream, error) {
	transform := pc.ComputeAdaptiveTransform()
	transformedPC := pc.ApplyTransform(transform)

	ot := octree.NewOctree(transformedPC, depth)
	voxelFeatures := ot.GetVoxelFeatures()
	voxelIndexMap := ot.GetVoxelIndexMap()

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
		CenterX:     transform.CenterX,
		CenterY:     transform.CenterY,
		CenterZ:     transform.CenterZ,
		ScaleX:      transform.ScaleX,
		ScaleY:      transform.ScaleY,
		ScaleZ:      transform.ScaleZ,
		RotXX:       transform.RotXX,
		RotXY:       transform.RotXY,
		RotXZ:       transform.RotXZ,
		RotYX:       transform.RotYX,
		RotYY:       transform.RotYY,
		RotYZ:       transform.RotYZ,
		RotZX:       transform.RotZX,
		RotZY:       transform.RotZY,
		RotZZ:       transform.RotZZ,
	}

	encodedVoxels := make([]EncodedVoxel, len(voxelFeatures))
	for i, vf := range voxelFeatures {
		voxelCenterX := header.BoundsMinX + float64(vf.Index.X)*ot.VoxelSize + ot.VoxelSize*0.5
		voxelCenterY := header.BoundsMinY + float64(vf.Index.Y)*ot.VoxelSize + ot.VoxelSize*0.5
		voxelCenterZ := header.BoundsMinZ + float64(vf.Index.Z)*ot.VoxelSize + ot.VoxelSize*0.5

		offsetX := vf.CentroidX - voxelCenterX
		offsetY := vf.CentroidY - voxelCenterY
		offsetZ := vf.CentroidZ - voxelCenterZ

		var smoothR, smoothG, smoothB float64
		nbrCount := 1.0
		smoothR += float64(vf.R)
		smoothG += float64(vf.G)
		smoothB += float64(vf.B)

		nbrIndices := ot.GetNeighborIndices(vf.Index)
		for _, ni := range nbrIndices {
			if vIdx, ok := voxelIndexMap[ni]; ok {
				nf := voxelFeatures[vIdx]
				w := 0.3
				smoothR += w * float64(nf.R)
				smoothG += w * float64(nf.G)
				smoothB += w * float64(nf.B)
				nbrCount += w
			}
		}

		smoothR /= nbrCount
		smoothG /= nbrCount
		smoothB /= nbrCount

		blendedR := float64(vf.R)*0.7 + smoothR*0.3
		blendedG := float64(vf.G)*0.7 + smoothG*0.3
		blendedB := float64(vf.B)*0.7 + smoothB*0.3

		encodedVoxels[i] = EncodedVoxel{
			IndexX:   uint16(vf.Index.X),
			IndexY:   uint16(vf.Index.Y),
			IndexZ:   uint16(vf.Index.Z),
			OffsetQX: quantizeOffset(offsetX, ot.VoxelSize),
			OffsetQY: quantizeOffset(offsetY, ot.VoxelSize),
			OffsetQZ: quantizeOffset(offsetZ, ot.VoxelSize),
			R:        uint8(clampF(blendedR, 0, 255)),
			G:        uint8(clampF(blendedG, 0, 255)),
			B:        uint8(clampF(blendedB, 0, 255)),
		}
	}

	encoded := serializeBitstream(header, encodedVoxels)

	return &Bitstream{
		Header:  header,
		Voxels:  encodedVoxels,
		Encoded: encoded,
	}, nil
}

func clampF(v, min, max float64) float64 {
	if v < min {
		return min
	}
	if v > max {
		return max
	}
	return v
}

func serializeBitstream(header BitstreamHeader, voxels []EncodedVoxel) []byte {
	buf := make([]byte, HeaderSize)

	binary.BigEndian.PutUint32(buf[0:4], header.Magic)
	binary.BigEndian.PutUint32(buf[4:8], header.Version)
	binary.BigEndian.PutUint32(buf[8:12], header.OctreeDepth)
	binary.BigEndian.PutUint32(buf[12:16], header.VoxelCount)
	binary.BigEndian.PutUint32(buf[16:20], header.PointCount)
	putFloat64BE(buf[20:28], header.BoundsMinX)
	putFloat64BE(buf[28:36], header.BoundsMinY)
	putFloat64BE(buf[36:44], header.BoundsMinZ)
	putFloat64BE(buf[44:52], header.VoxelSize)
	putFloat64BE(buf[64:72], header.CenterX)
	putFloat64BE(buf[72:80], header.CenterY)
	putFloat64BE(buf[80:88], header.CenterZ)
	putFloat64BE(buf[88:96], header.ScaleX)
	putFloat64BE(buf[96:104], header.ScaleY)
	putFloat64BE(buf[104:112], header.ScaleZ)
	putFloat64BE(buf[112:120], header.RotXX)
	putFloat64BE(buf[120:128], header.RotXY)
	putFloat64BE(buf[128:136], header.RotXZ)
	putFloat64BE(buf[136:144], header.RotYX)
	putFloat64BE(buf[144:152], header.RotYY)
	putFloat64BE(buf[152:160], header.RotYZ)
	putFloat64BE(buf[160:168], header.RotZX)
	putFloat64BE(buf[168:176], header.RotZY)
	putFloat64BE(buf[176:184], header.RotZZ)

	for _, v := range voxels {
		voxelBuf := make([]byte, 9)
		binary.BigEndian.PutUint16(voxelBuf[0:2], v.IndexX)
		binary.BigEndian.PutUint16(voxelBuf[2:4], v.IndexY)
		binary.BigEndian.PutUint16(voxelBuf[4:6], v.IndexZ)
		voxelBuf[6] = byte(v.OffsetQX)
		voxelBuf[7] = byte(v.OffsetQY)
		voxelBuf[8] = byte(v.OffsetQZ)
		buf = append(buf, voxelBuf...)
		buf = append(buf, v.R, v.G, v.B)
	}

	return buf
}

func putFloat64BE(buf []byte, v float64) {
	binary.BigEndian.PutUint64(buf, math.Float64bits(v))
}

func readFloat64BE(buf []byte, offset int) float64 {
	return math.Float64frombits(binary.BigEndian.Uint64(buf[offset : offset+8]))
}

func headerToTransform(header BitstreamHeader) pointcloud.AffineTransform {
	return pointcloud.AffineTransform{
		CenterX: header.CenterX,
		CenterY: header.CenterY,
		CenterZ: header.CenterZ,
		ScaleX:  header.ScaleX,
		ScaleY:  header.ScaleY,
		ScaleZ:  header.ScaleZ,
		RotXX:   header.RotXX,
		RotXY:   header.RotXY,
		RotXZ:   header.RotXZ,
		RotYX:   header.RotYX,
		RotYY:   header.RotYY,
		RotYZ:   header.RotYZ,
		RotZX:   header.RotZX,
		RotZY:   header.RotZY,
		RotZZ:   header.RotZZ,
	}
}

type voxelEntry struct {
	idxX, idxY, idxZ uint16
	offsetQX, offsetQY, offsetQZ int8
	r, g, b          uint8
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
	}

	if header.Version >= 2 && len(bitstreamData) >= 184 {
		header.CenterX = readFloat64BE(bitstreamData, 64)
		header.CenterY = readFloat64BE(bitstreamData, 72)
		header.CenterZ = readFloat64BE(bitstreamData, 80)
		header.ScaleX = readFloat64BE(bitstreamData, 88)
		header.ScaleY = readFloat64BE(bitstreamData, 96)
		header.ScaleZ = readFloat64BE(bitstreamData, 104)
		header.RotXX = readFloat64BE(bitstreamData, 112)
		header.RotXY = readFloat64BE(bitstreamData, 120)
		header.RotXZ = readFloat64BE(bitstreamData, 128)
		header.RotYX = readFloat64BE(bitstreamData, 136)
		header.RotYY = readFloat64BE(bitstreamData, 144)
		header.RotYZ = readFloat64BE(bitstreamData, 152)
		header.RotZX = readFloat64BE(bitstreamData, 160)
		header.RotZY = readFloat64BE(bitstreamData, 168)
		header.RotZZ = readFloat64BE(bitstreamData, 176)
	}

	if header.Magic != MagicNumber {
		return nil, nil, fmt.Errorf("invalid magic number: 0x%08X", header.Magic)
	}

	if header.VoxelCount > MaxVoxelCount {
		return nil, nil, fmt.Errorf("voxel count too large: %d", header.VoxelCount)
	}

	offset := HeaderSize
	entries := make([]voxelEntry, 0, header.VoxelCount)
	colorMap := make(map[[3]uint16][3]uint8)

	entrySize := 12
	if header.Version >= 3 {
		entrySize = 12
	}

	for v := uint32(0); v < header.VoxelCount; v++ {
		if offset+entrySize > len(bitstreamData) {
			break
		}

		idxX := binary.BigEndian.Uint16(bitstreamData[offset : offset+2])
		idxY := binary.BigEndian.Uint16(bitstreamData[offset+2 : offset+4])
		idxZ := binary.BigEndian.Uint16(bitstreamData[offset+4 : offset+6])
		oqX := int8(bitstreamData[offset+6])
		oqY := int8(bitstreamData[offset+7])
		oqZ := int8(bitstreamData[offset+8])
		r := bitstreamData[offset+9]
		g := bitstreamData[offset+10]
		b := bitstreamData[offset+11]
		offset += 12

		key := [3]uint16{idxX, idxY, idxZ}
		colorMap[key] = [3]uint8{r, g, b}
		entries = append(entries, voxelEntry{
			idxX: idxX, idxY: idxY, idxZ: idxZ,
			offsetQX: oqX, offsetQY: oqY, offsetQZ: oqZ,
			r: r, g: g, b: b,
		})
	}

	resolution := uint32(1) << header.OctreeDepth
	_ = resolution

	smoothedEntries := make([]voxelEntry, len(entries))
	for i, e := range entries {
		smoothed := e

		var sumR, sumG, sumB float64
		nbrCount := 1.0
		sumR += float64(e.r)
		sumG += float64(e.g)
		sumB += float64(e.b)

		for dx := -1; dx <= 1; dx++ {
			for dy := -1; dy <= 1; dy++ {
				for dz := -1; dz <= 1; dz++ {
					if dx == 0 && dy == 0 && dz == 0 {
						continue
					}
					nx := int(e.idxX) + dx
					ny := int(e.idxY) + dy
					nz := int(e.idxZ) + dz
					nkey := [3]uint16{uint16(nx), uint16(ny), uint16(nz)}
					if nc, ok := colorMap[nkey]; ok {
						dist := math.Sqrt(float64(dx*dx+dy*dy+dz*dz))
						w := 0.2 / dist
						sumR += w * float64(nc[0])
						sumG += w * float64(nc[1])
						sumB += w * float64(nc[2])
						nbrCount += w
					}
				}
			}
		}

		smoothR := float64(e.r)*0.85 + (sumR/nbrCount)*0.15
		smoothG := float64(e.g)*0.85 + (sumG/nbrCount)*0.15
		smoothB := float64(e.b)*0.85 + (sumB/nbrCount)*0.15

		smoothed.r = uint8(clampF(smoothR, 0, 255))
		smoothed.g = uint8(clampF(smoothG, 0, 255))
		smoothed.b = uint8(clampF(smoothB, 0, 255))

		smoothedEntries[i] = smoothed
	}

	points := make([]pointcloud.Point, 0, len(smoothedEntries))
	voxelSize := header.VoxelSize

	for _, entry := range smoothedEntries {
		voxelCenterX := header.BoundsMinX + float64(entry.idxX)*voxelSize + voxelSize*0.5
		voxelCenterY := header.BoundsMinY + float64(entry.idxY)*voxelSize + voxelSize*0.5
		voxelCenterZ := header.BoundsMinZ + float64(entry.idxZ)*voxelSize + voxelSize*0.5

		px := voxelCenterX + dequantizeOffset(entry.offsetQX, voxelSize)
		py := voxelCenterY + dequantizeOffset(entry.offsetQY, voxelSize)
		pz := voxelCenterZ + dequantizeOffset(entry.offsetQZ, voxelSize)

		points = append(points, pointcloud.Point{
			X: px,
			Y: py,
			Z: pz,
			R: entry.r,
			G: entry.g,
			B: entry.b,
		})
	}

	reconstructedPC := pointcloud.NewPointCloud(points)

	if header.Version >= 2 {
		hasTransform := header.RotXX != 0 || header.RotYY != 0 || header.RotZZ != 0
		if hasTransform {
			transform := headerToTransform(header)
			reconstructedPC = reconstructedPC.InverseTransform(transform)
		}
	}

	return reconstructedPC, &header, nil
}

func CompressionRatio(originalSize, compressedSize int64) float64 {
	if compressedSize == 0 {
		return 0
	}
	return float64(originalSize) / float64(compressedSize)
}
