package metrics

import (
	"math"

	"github.com/pointcloud-codec/pkg/pointcloud"
)

func PSNR(original, reconstructed *pointcloud.PointCloud) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}

	mseXYZ := chamferMSE(original, reconstructed, false)
	mseRGB := chamferMSERGB(original, reconstructed)

	mseTotal := (mseXYZ + mseRGB) / 2.0
	if mseTotal == 0 {
		return math.Inf(1)
	}

	return 10.0 * math.Log10(255.0*255.0/mseTotal)
}

func PSNRXYZ(original, reconstructed *pointcloud.PointCloud) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}

	minX, minY, minZ, maxX, maxY, maxZ := original.Bounds()
	rangeX := maxX - minX
	rangeY := maxY - minY
	rangeZ := maxZ - minZ
	maxRange := math.Max(math.Max(rangeX, rangeY), rangeZ)
	if maxRange < 1e-10 {
		maxRange = 1.0
	}

	sumDist := 0.0
	count := 0

	for i := 0; i < reconstructed.Size(); i++ {
		rp := reconstructed.Points[i]
		bestDist := math.Inf(1)
		for j := 0; j < original.Size(); j++ {
			op := original.Points[j]
			dx := rp.X - op.X
			dy := rp.Y - op.Y
			dz := rp.Z - op.Z
			d := dx*dx + dy*dy + dz*dz
			if d < bestDist {
				bestDist = d
			}
		}
		normalizedDist := bestDist / (maxRange * maxRange) * 255.0 * 255.0
		sumDist += normalizedDist
		count++
	}

	for i := 0; i < original.Size(); i++ {
		op := original.Points[i]
		bestDist := math.Inf(1)
		for j := 0; j < reconstructed.Size(); j++ {
			rp := reconstructed.Points[j]
			dx := op.X - rp.X
			dy := op.Y - rp.Y
			dz := op.Z - rp.Z
			d := dx*dx + dy*dy + dz*dz
			if d < bestDist {
				bestDist = d
			}
		}
		normalizedDist := bestDist / (maxRange * maxRange) * 255.0 * 255.0
		sumDist += normalizedDist
		count++
	}

	mse := sumDist / float64(count)
	if mse == 0 {
		return math.Inf(1)
	}
	return 10.0 * math.Log10(255.0*255.0/mse)
}

func PSNRRGB(original, reconstructed *pointcloud.PointCloud) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}

	mseRGB := chamferMSERGB(original, reconstructed)
	if mseRGB == 0 {
		return math.Inf(1)
	}
	return 10.0 * math.Log10(255.0*255.0/mseRGB)
}

func chamferMSE(original, reconstructed *pointcloud.PointCloud, rgbOnly bool) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}

	var sum float64
	count := 0

	for i := 0; i < reconstructed.Size(); i++ {
		rp := reconstructed.Points[i]
		bestDist := math.Inf(1)
		var bestOp pointcloud.Point
		for j := 0; j < original.Size(); j++ {
			op := original.Points[j]
			dx := rp.X - op.X
			dy := rp.Y - op.Y
			dz := rp.Z - op.Z
			d := dx*dx + dy*dy + dz*dz
			if d < bestDist {
				bestDist = d
				bestOp = op
			}
		}
		if rgbOnly {
			dr := float64(rp.R) - float64(bestOp.R)
			dg := float64(rp.G) - float64(bestOp.G)
			db := float64(rp.B) - float64(bestOp.B)
			sum += dr*dr + dg*dg + db*db
		} else {
			dx := rp.X - bestOp.X
			dy := rp.Y - bestOp.Y
			dz := rp.Z - bestOp.Z
			sum += dx*dx + dy*dy + dz*dz
		}
		count++
	}

	if rgbOnly {
		return sum / float64(count*3)
	}
	return sum / float64(count*3)
}

func chamferMSERGB(original, reconstructed *pointcloud.PointCloud) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}

	var sum float64
	count := 0

	for i := 0; i < reconstructed.Size(); i++ {
		rp := reconstructed.Points[i]
		bestDist := math.Inf(1)
		var bestOp pointcloud.Point
		for j := 0; j < original.Size(); j++ {
			op := original.Points[j]
			dx := rp.X - op.X
			dy := rp.Y - op.Y
			dz := rp.Z - op.Z
			d := dx*dx + dy*dy + dz*dz
			if d < bestDist {
				bestDist = d
				bestOp = op
			}
		}
		dr := float64(rp.R) - float64(bestOp.R)
		dg := float64(rp.G) - float64(bestOp.G)
		db := float64(rp.B) - float64(bestOp.B)
		sum += dr*dr + dg*dg + db*db
		count++
	}

	return sum / float64(count*3)
}

func CompressionRatio(originalSize, compressedSize int64) float64 {
	if compressedSize == 0 {
		return 0
	}
	return float64(originalSize) / float64(compressedSize)
}

func BitsPerPoint(compressedSize int64, pointCount int) float64 {
	if pointCount == 0 {
		return 0
	}
	return float64(compressedSize*8) / float64(pointCount)
}
