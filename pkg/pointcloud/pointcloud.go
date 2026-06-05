package pointcloud

type Point struct {
	X, Y, Z float64
	R, G, B uint8
}

type PointCloud struct {
	Points []Point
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
