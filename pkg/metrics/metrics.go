package metrics

import (
	"math"

	"github.com/pointcloud-codec/pkg/pointcloud"
)

func PSNR(original, reconstructed *pointcloud.PointCloud) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}

	n := min(original.Size(), reconstructed.Size())

	mseXYZ := computeMSE(original.Points[:n], reconstructed.Points[:n], false)
	mseRGB := computeMSE(original.Points[:n], reconstructed.Points[:n], true)

	mseTotal := (mseXYZ + mseRGB) / 2.0
	if mseTotal == 0 {
		return math.Inf(1)
	}

	maxVal := 255.0
	psnr := 10.0 * math.Log10(maxVal*maxVal/mseTotal)
	return psnr
}

func PSNRXYZ(original, reconstructed *pointcloud.PointCloud) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}
	n := min(original.Size(), reconstructed.Size())
	mse := computeMSE(original.Points[:n], reconstructed.Points[:n], false)
	if mse == 0 {
		return math.Inf(1)
	}
	return 10.0 * math.Log10(255.0*255.0/mse)
}

func PSNRRGB(original, reconstructed *pointcloud.PointCloud) float64 {
	if original.Size() == 0 || reconstructed.Size() == 0 {
		return 0
	}
	n := min(original.Size(), reconstructed.Size())
	mse := computeMSE(original.Points[:n], reconstructed.Points[:n], true)
	if mse == 0 {
		return math.Inf(1)
	}
	return 10.0 * math.Log10(255.0*255.0/mse)
}

func computeMSE(orig, recon []pointcloud.Point, rgbOnly bool) float64 {
	if len(orig) == 0 {
		return 0
	}

	var sum float64
	for i := 0; i < len(orig); i++ {
		if rgbOnly {
			dr := float64(orig[i].R) - float64(recon[i].R)
			dg := float64(orig[i].G) - float64(recon[i].G)
			db := float64(orig[i].B) - float64(recon[i].B)
			sum += dr*dr + dg*dg + db*db
		} else {
			dx := scaleCoord(orig[i].X) - scaleCoord(recon[i].X)
			dy := scaleCoord(orig[i].Y) - scaleCoord(recon[i].Y)
			dz := scaleCoord(orig[i].Z) - scaleCoord(recon[i].Z)
			sum += dx*dx + dy*dy + dz*dz
		}
	}

	if rgbOnly {
		return sum / float64(len(orig)*3)
	}
	return sum / float64(len(orig)*3)
}

func scaleCoord(v float64) float64 {
	return v * 10.0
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
