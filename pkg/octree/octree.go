package octree

import (
	"math"

	"github.com/pointcloud-codec/pkg/pointcloud"
)

type OctantIndex struct {
	X, Y, Z uint32
}

type Voxel struct {
	Index    OctantIndex
	Points   []pointcloud.Point
	Centroid pointcloud.Point
	Depth    int
}

type OctreeNode struct {
	Children [8]*OctreeNode
	IsLeaf   bool
	Depth    int
	MinX, MinY, MinZ float64
	Size    float64
}

type Octree struct {
	Root      *OctreeNode
	Depth     int
	Voxels    []Voxel
	BoundsMin [3]float64
	BoundsMax [3]float64
	VoxelSize float64
	voxelMap  map[OctantIndex]int
	resolution uint32
}

func NewOctree(pc *pointcloud.PointCloud, depth int) *Octree {
	minX, minY, minZ, maxX, maxY, maxZ := pc.Bounds()
	padding := 1e-6
	maxExtent := math.Max(math.Max(maxX-minX, maxY-minY), maxZ-minZ) + padding
	voxelSize := maxExtent / float64(uint32(1)<<uint(depth))

	ot := &Octree{
		Depth:      depth,
		BoundsMin:  [3]float64{minX - padding, minY - padding, minZ - padding},
		BoundsMax:  [3]float64{minX - padding + maxExtent, minY - padding + maxExtent, minZ - padding + maxExtent},
		VoxelSize:  voxelSize,
		resolution: uint32(1) << uint(depth),
	}

	ot.Root = &OctreeNode{
		IsLeaf: depth == 0,
		Depth:  0,
		MinX:   ot.BoundsMin[0],
		MinY:   ot.BoundsMin[1],
		MinZ:   ot.BoundsMin[2],
		Size:   maxExtent,
	}

	voxelMap := make(map[OctantIndex][]pointcloud.Point)

	for _, p := range pc.Points {
		vx := uint32((p.X - ot.BoundsMin[0]) / voxelSize)
		vy := uint32((p.Y - ot.BoundsMin[1]) / voxelSize)
		vz := uint32((p.Z - ot.BoundsMin[2]) / voxelSize)
		if vx >= ot.resolution {
			vx = ot.resolution - 1
		}
		if vy >= ot.resolution {
			vy = ot.resolution - 1
		}
		if vz >= ot.resolution {
			vz = ot.resolution - 1
		}
		idx := OctantIndex{X: vx, Y: vy, Z: vz}
		voxelMap[idx] = append(voxelMap[idx], p)
	}

	ot.Voxels = make([]Voxel, 0, len(voxelMap))
	ot.voxelMap = make(map[OctantIndex]int, len(voxelMap))
	for idx, pts := range voxelMap {
		centroid := computeCentroid(pts)
		i := len(ot.Voxels)
		ot.Voxels = append(ot.Voxels, Voxel{
			Index:    idx,
			Points:   pts,
			Centroid: centroid,
			Depth:    depth,
		})
		ot.voxelMap[idx] = i
	}

	ot.buildSubtree(ot.Root, pc.Points, depth)

	return ot
}

func (ot *Octree) buildSubtree(node *OctreeNode, points []pointcloud.Point, remainingDepth int) {
	if remainingDepth == 0 || len(points) == 0 {
		node.IsLeaf = true
		return
	}

	halfSize := node.Size / 2.0
	childPoints := make([][]pointcloud.Point, 8)

	for _, p := range points {
		cx := 0
		if p.X >= node.MinX+halfSize {
			cx = 1
		}
		cy := 0
		if p.Y >= node.MinY+halfSize {
			cy = 1
		}
		cz := 0
		if p.Z >= node.MinZ+halfSize {
			cz = 1
		}
		childIdx := cx + cy*2 + cz*4
		childPoints[childIdx] = append(childPoints[childIdx], p)
	}

	for i := 0; i < 8; i++ {
		cx := i & 1
		cy := (i >> 1) & 1
		cz := (i >> 2) & 1

		childNode := &OctreeNode{
			Depth:  node.Depth + 1,
			IsLeaf: remainingDepth == 1,
			MinX:   node.MinX + float64(cx)*halfSize,
			MinY:   node.MinY + float64(cy)*halfSize,
			MinZ:   node.MinZ + float64(cz)*halfSize,
			Size:   halfSize,
		}

		if len(childPoints[i]) > 0 {
			ot.buildSubtree(childNode, childPoints[i], remainingDepth-1)
		}
		node.Children[i] = childNode
	}
}

func computeCentroid(pts []pointcloud.Point) pointcloud.Point {
	if len(pts) == 0 {
		return pointcloud.Point{}
	}
	var sumX, sumY, sumZ float64
	var sumR, sumG, sumB uint32
	for _, p := range pts {
		sumX += p.X
		sumY += p.Y
		sumZ += p.Z
		sumR += uint32(p.R)
		sumG += uint32(p.G)
		sumB += uint32(p.B)
	}
	n := float64(len(pts))
	return pointcloud.Point{
		X: sumX / n,
		Y: sumY / n,
		Z: sumZ / n,
		R: uint8(sumR / uint32(len(pts))),
		G: uint8(sumG / uint32(len(pts))),
		B: uint8(sumB / uint32(len(pts))),
	}
}

func (ot *Octree) GetVoxelFeatures() []VoxelFeature {
	features := make([]VoxelFeature, len(ot.Voxels))
	for i, v := range ot.Voxels {
		features[i] = ot.computeVoxelFeature(v)
	}
	return features
}

func (ot *Octree) computeVoxelFeature(v Voxel) VoxelFeature {
	feature := VoxelFeature{
		Index:      v.Index,
		CentroidX:  v.Centroid.X,
		CentroidY:  v.Centroid.Y,
		CentroidZ:  v.Centroid.Z,
		R:          float64(v.Centroid.R),
		G:          float64(v.Centroid.G),
		B:          float64(v.Centroid.B),
		PointCount: len(v.Points),
	}

	if len(v.Points) > 1 {
		var varX, varY, varZ float64
		for _, p := range v.Points {
			dx := p.X - v.Centroid.X
			dy := p.Y - v.Centroid.Y
			dz := p.Z - v.Centroid.Z
			varX += dx * dx
			varY += dy * dy
			varZ += dz * dz
		}
		n := float64(len(v.Points))
		feature.VarianceX = varX / n
		feature.VarianceY = varY / n
		feature.VarianceZ = varZ / n
	}

	nbrFeatures := ot.GetNeighborFeatures(v.Index)
	if len(nbrFeatures) > 0 {
		var nbrAvgX, nbrAvgY, nbrAvgZ float64
		var nbrAvgR, nbrAvgG, nbrAvgB float64
		for _, nf := range nbrFeatures {
			nbrAvgX += nf.CentroidX
			nbrAvgY += nf.CentroidY
			nbrAvgZ += nf.CentroidZ
			nbrAvgR += nf.R
			nbrAvgG += nf.G
			nbrAvgB += nf.B
		}
		nn := float64(len(nbrFeatures))
		feature.NeighborAvgX = nbrAvgX / nn
		feature.NeighborAvgY = nbrAvgY / nn
		feature.NeighborAvgZ = nbrAvgZ / nn
		feature.NeighborAvgR = nbrAvgR / nn
		feature.NeighborAvgG = nbrAvgG / nn
		feature.NeighborAvgB = nbrAvgB / nn
		feature.NeighborCount = len(nbrFeatures)
	}

	return feature
}

func (ot *Octree) GetNeighborIndices(idx OctantIndex) []OctantIndex {
	var neighbors []OctantIndex
	for dx := -1; dx <= 1; dx++ {
		for dy := -1; dy <= 1; dy++ {
			for dz := -1; dz <= 1; dz++ {
				if dx == 0 && dy == 0 && dz == 0 {
					continue
				}
				nx := int(idx.X) + dx
				ny := int(idx.Y) + dy
				nz := int(idx.Z) + dz
				if nx >= 0 && nx < int(ot.resolution) &&
					ny >= 0 && ny < int(ot.resolution) &&
					nz >= 0 && nz < int(ot.resolution) {
					neighbors = append(neighbors, OctantIndex{X: uint32(nx), Y: uint32(ny), Z: uint32(nz)})
				}
			}
		}
	}
	return neighbors
}

func (ot *Octree) GetNeighborFeatures(idx OctantIndex) []VoxelFeature {
	neighborIndices := ot.GetNeighborIndices(idx)
	var features []VoxelFeature
	for _, ni := range neighborIndices {
		if voxelIdx, ok := ot.voxelMap[ni]; ok {
			features = append(features, ot.computeBaseVoxelFeature(ot.Voxels[voxelIdx]))
		}
	}
	return features
}

func (ot *Octree) computeBaseVoxelFeature(v Voxel) VoxelFeature {
	feature := VoxelFeature{
		Index:      v.Index,
		CentroidX:  v.Centroid.X,
		CentroidY:  v.Centroid.Y,
		CentroidZ:  v.Centroid.Z,
		R:          float64(v.Centroid.R),
		G:          float64(v.Centroid.G),
		B:          float64(v.Centroid.B),
		PointCount: len(v.Points),
	}
	if len(v.Points) > 1 {
		var varX, varY, varZ float64
		for _, p := range v.Points {
			dx := p.X - v.Centroid.X
			dy := p.Y - v.Centroid.Y
			dz := p.Z - v.Centroid.Z
			varX += dx * dx
			varY += dy * dy
			varZ += dz * dz
		}
		n := float64(len(v.Points))
		feature.VarianceX = varX / n
		feature.VarianceY = varY / n
		feature.VarianceZ = varZ / n
	}
	return feature
}

func (ot *Octree) GetVoxelIndexMap() map[OctantIndex]int {
	return ot.voxelMap
}

type VoxelFeature struct {
	Index        OctantIndex
	CentroidX    float64
	CentroidY    float64
	CentroidZ    float64
	R, G, B      float64
	PointCount   int
	VarianceX    float64
	VarianceY    float64
	VarianceZ    float64
	NeighborAvgX float64
	NeighborAvgY float64
	NeighborAvgZ float64
	NeighborAvgR float64
	NeighborAvgG float64
	NeighborAvgB float64
	NeighborCount int
}

func (ot *Octree) ReconstructPointCloud() *pointcloud.PointCloud {
	points := make([]pointcloud.Point, 0, len(ot.Voxels))
	for _, v := range ot.Voxels {
		points = append(points, v.Centroid)
	}
	return pointcloud.NewPointCloud(points)
}
