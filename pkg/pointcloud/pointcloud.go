package pointcloud

import (
	"math"
)

type Point struct {
	X, Y, Z float64
	R, G, B uint8
}

type PointCloud struct {
	Points []Point
}

type AffineTransform struct {
	CenterX, CenterY, CenterZ float64
	ScaleX, ScaleY, ScaleZ   float64
	RotXX, RotXY, RotXZ      float64
	RotYX, RotYY, RotYZ      float64
	RotZX, RotZY, RotZZ      float64
	OrigMinX, OrigMinY, OrigMinZ float64
	OrigMaxX, OrigMaxY, OrigMaxZ float64
}

func IdentityTransform() AffineTransform {
	return AffineTransform{
		ScaleX: 1, ScaleY: 1, ScaleZ: 1,
		RotXX: 1, RotYY: 1, RotZZ: 1,
	}
}

func (pc *PointCloud) ComputeAdaptiveTransform() AffineTransform {
	t := AffineTransform{}

	if pc.Size() == 0 {
		return IdentityTransform()
	}

	n := float64(pc.Size())
	var sumX, sumY, sumZ float64
	for _, p := range pc.Points {
		sumX += p.X
		sumY += p.Y
		sumZ += p.Z
	}
	t.CenterX = sumX / n
	t.CenterY = sumY / n
	t.CenterZ = sumZ / n

	var cxx, cyy, czz float64
	var cxy, cxz, cyz float64
	for _, p := range pc.Points {
		dx := p.X - t.CenterX
		dy := p.Y - t.CenterY
		dz := p.Z - t.CenterZ
		cxx += dx * dx
		cyy += dy * dy
		czz += dz * dz
		cxy += dx * dy
		cxz += dx * dz
		cyz += dy * dz
	}
	cxx /= n
	cyy /= n
	czz /= n
	cxy /= n
	cxz /= n
	cyz /= n

	eigVecs := powerIteration3x3(cxx, cxy, cxz, cyy, cyz, czz)
	t.RotXX, t.RotXY, t.RotXZ = eigVecs[0][0], eigVecs[0][1], eigVecs[0][2]
	t.RotYX, t.RotYY, t.RotYZ = eigVecs[1][0], eigVecs[1][1], eigVecs[1][2]
	t.RotZX, t.RotZY, t.RotZZ = eigVecs[2][0], eigVecs[2][1], eigVecs[2][2]

	transformed := pc.ApplyTransform(t)

	var maxExtX, maxExtY, maxExtZ float64
	for _, p := range transformed.Points {
		ax := math.Abs(p.X)
		ay := math.Abs(p.Y)
		az := math.Abs(p.Z)
		if ax > maxExtX {
			maxExtX = ax
		}
		if ay > maxExtY {
			maxExtY = ay
		}
		if az > maxExtZ {
			maxExtZ = az
		}
	}

	minExtent := math.Min(math.Min(maxExtX, maxExtY), maxExtZ)
	if minExtent > 1e-10 {
		aspectX := maxExtX / minExtent
		aspectY := maxExtY / minExtent
		aspectZ := maxExtZ / minExtent
		if aspectX > 1.0 {
			t.ScaleX = 1.0 / aspectX
		} else {
			t.ScaleX = 1.0
		}
		if aspectY > 1.0 {
			t.ScaleY = 1.0 / aspectY
		} else {
			t.ScaleY = 1.0
		}
		if aspectZ > 1.0 {
			t.ScaleZ = 1.0 / aspectZ
		} else {
			t.ScaleZ = 1.0
		}
	} else {
		t.ScaleX = 1.0
		t.ScaleY = 1.0
		t.ScaleZ = 1.0
	}

	t.OrigMinX, t.OrigMinY, t.OrigMinZ, t.OrigMaxX, t.OrigMaxY, t.OrigMaxZ = pc.Bounds()

	return t
}

func powerIteration3x3(cxx, cxy, cxz, cyy, cyz, czz float64) [3][3]float64 {
	v0 := [3]float64{1, 0, 0}

	for i := 0; i < 50; i++ {
		rx := cxx*v0[0] + cxy*v0[1] + cxz*v0[2]
		ry := cxy*v0[0] + cyy*v0[1] + cyz*v0[2]
		rz := cxz*v0[0] + cyz*v0[1] + czz*v0[2]
		norm := math.Sqrt(rx*rx + ry*ry + rz*rz)
		if norm < 1e-15 {
			break
		}
		v0 = [3]float64{rx / norm, ry / norm, rz / norm}
	}

	v1 := [3]float64{0, 1, 0}
	dot := v0[0]*v1[0] + v0[1]*v1[1] + v0[2]*v1[2]
	v1[0] -= dot * v0[0]
	v1[1] -= dot * v0[1]
	v1[2] -= dot * v0[2]
	norm := math.Sqrt(v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2])
	if norm < 1e-15 {
		v1 = [3]float64{0, 0, 1}
		dot = v0[0]*v1[0] + v0[1]*v1[1] + v0[2]*v1[2]
		v1[0] -= dot * v0[0]
		v1[1] -= dot * v0[1]
		v1[2] -= dot * v0[2]
		norm = math.Sqrt(v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2])
	}
	v1 = [3]float64{v1[0] / norm, v1[1] / norm, v1[2] / norm}

	for i := 0; i < 30; i++ {
		rx := cxx*v1[0] + cxy*v1[1] + cxz*v1[2]
		ry := cxy*v1[0] + cyy*v1[1] + cyz*v1[2]
		rz := cxz*v1[0] + cyz*v1[1] + czz*v1[2]
		dot0 := v0[0]*rx + v0[1]*ry + v0[2]*rz
		rx -= dot0 * v0[0]
		ry -= dot0 * v0[1]
		rz -= dot0 * v0[2]
		norm := math.Sqrt(rx*rx + ry*ry + rz*rz)
		if norm < 1e-15 {
			break
		}
		v1 = [3]float64{rx / norm, ry / norm, rz / norm}
	}

	v2 := [3]float64{
		v0[1]*v1[2] - v0[2]*v1[1],
		v0[2]*v1[0] - v0[0]*v1[2],
		v0[0]*v1[1] - v0[1]*v1[0],
	}

	return [3][3]float64{v0, v1, v2}
}

func (pc *PointCloud) ApplyTransform(t AffineTransform) *PointCloud {
	result := &PointCloud{Points: make([]Point, len(pc.Points))}
	for i, p := range pc.Points {
		dx := p.X - t.CenterX
		dy := p.Y - t.CenterY
		dz := p.Z - t.CenterZ

		rx := t.RotXX*dx + t.RotXY*dy + t.RotXZ*dz
		ry := t.RotYX*dx + t.RotYY*dy + t.RotYZ*dz
		rz := t.RotZX*dx + t.RotZY*dy + t.RotZZ*dz

		result.Points[i] = Point{
			X: rx * t.ScaleX,
			Y: ry * t.ScaleY,
			Z: rz * t.ScaleZ,
			R: p.R,
			G: p.G,
			B: p.B,
		}
	}
	return result
}

func (pc *PointCloud) InverseTransform(t AffineTransform) *PointCloud {
	result := &PointCloud{Points: make([]Point, len(pc.Points))}
	invScaleX := 1.0
	invScaleY := 1.0
	invScaleZ := 1.0
	if t.ScaleX != 0 {
		invScaleX = 1.0 / t.ScaleX
	}
	if t.ScaleY != 0 {
		invScaleY = 1.0 / t.ScaleY
	}
	if t.ScaleZ != 0 {
		invScaleZ = 1.0 / t.ScaleZ
	}

	for i, p := range pc.Points {
		sx := p.X * invScaleX
		sy := p.Y * invScaleY
		sz := p.Z * invScaleZ

		dx := t.RotXX*sx + t.RotYX*sy + t.RotZX*sz
		dy := t.RotXY*sx + t.RotYY*sy + t.RotZY*sz
		dz := t.RotXZ*sx + t.RotYZ*sy + t.RotZZ*sz

		result.Points[i] = Point{
			X: dx + t.CenterX,
			Y: dy + t.CenterY,
			Z: dz + t.CenterZ,
			R: p.R,
			G: p.G,
			B: p.B,
		}
	}
	return result
}

func (pc *PointCloud) Bounds() (minX, minY, minZ, maxX, maxY, maxZ float64) {
	if len(pc.Points) == 0 {
		return 0, 0, 0, 0, 0, 0
	}
	minX, minY, minZ = pc.Points[0].X, pc.Points[0].Y, pc.Points[0].Z
	maxX, maxY, maxZ = pc.Points[0].X, pc.Points[0].Y, pc.Points[0].Z
	for _, p := range pc.Points[1:] {
		if p.X < minX {
			minX = p.X
		}
		if p.Y < minY {
			minY = p.Y
		}
		if p.Z < minZ {
			minZ = p.Z
		}
		if p.X > maxX {
			maxX = p.X
		}
		if p.Y > maxY {
			maxY = p.Y
		}
		if p.Z > maxZ {
			maxZ = p.Z
		}
	}
	return
}

func (pc *PointCloud) Size() int {
	return len(pc.Points)
}

func NewPointCloud(points []Point) *PointCloud {
	return &PointCloud{Points: points}
}
