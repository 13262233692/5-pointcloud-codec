package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/pointcloud-codec/pkg/autoencoder"
	"github.com/pointcloud-codec/pkg/codec"
	"github.com/pointcloud-codec/pkg/metrics"
	"github.com/pointcloud-codec/pkg/parser"
	"github.com/pointcloud-codec/pkg/pointcloud"
)

type CompressionResult struct {
	File             string  `json:"file"`
	Format           string  `json:"format"`
	OriginalSize     int64   `json:"original_size"`
	CompressedSize   int64   `json:"compressed_size"`
	CompressionRatio float64 `json:"compression_ratio"`
	PointCount       int     `json:"point_count"`
	VoxelCount       int     `json:"voxel_count"`
	PSNRXYZ          float64 `json:"psnr_xyz"`
	PSNRRGB          float64 `json:"psnr_rgb"`
	BitsPerPoint     float64 `json:"bits_per_point"`
	Duration         string  `json:"duration"`
	Error            string  `json:"error,omitempty"`
}

type BatchReport struct {
	TotalFiles       int                  `json:"total_files"`
	SuccessFiles     int                  `json:"success_files"`
	FailedFiles      int                  `json:"failed_files"`
	AvgCompressionRatio float64           `json:"avg_compression_ratio"`
	AvgPSNR          float64              `json:"avg_psnr"`
	TotalOriginalSize int64               `json:"total_original_size"`
	TotalCompressedSize int64             `json:"total_compressed_size"`
	Results          []CompressionResult  `json:"results"`
}

func main() {
	inputPath := flag.String("input", "", "input file or directory")
	outputDir := flag.String("output", "./output", "output directory for compressed files")
	depth := flag.Int("depth", 8, "octree depth")
	quantStep := flag.Float64("quant", 0.01, "quantization step size")
	weightsPath := flag.String("weights", "", "path to pretrained autoencoder weights")
	decompress := flag.Bool("decompress", false, "decompress mode (input is .pcc file)")
	reportPath := flag.String("report", "", "path to save JSON report")
	verbose := flag.Bool("v", false, "verbose output")
	flag.Parse()

	if *inputPath == "" {
		fmt.Fprintln(os.Stderr, "Usage: pccli -input <path> [options]")
		flag.PrintDefaults()
		os.Exit(1)
	}

	ae := autoencoder.New()
	if *weightsPath != "" {
		if err := ae.LoadWeights(*weightsPath); err != nil {
			log.Printf("Warning: failed to load weights: %v, using defaults", err)
		} else {
			log.Printf("Loaded pretrained weights from %s", *weightsPath)
		}
	}

	os.MkdirAll(*outputDir, 0755)

	if *decompress {
		err := decompressFile(*inputPath, *outputDir, ae, *verbose)
		if err != nil {
			log.Fatalf("Decompression failed: %v", err)
		}
		return
	}

	info, err := os.Stat(*inputPath)
	if err != nil {
		log.Fatalf("Cannot access input path: %v", err)
	}

	var results []CompressionResult

	if info.IsDir() {
		results = processDirectory(*inputPath, *outputDir, *depth, *quantStep, ae, *verbose)
	} else {
		result := processFile(*inputPath, *outputDir, *depth, *quantStep, ae, *verbose)
		results = append(results, result)
	}

	report := generateReport(results)
	printReport(report)

	if *reportPath != "" {
		data, _ := json.MarshalIndent(report, "", "  ")
		os.WriteFile(*reportPath, data, 0644)
		log.Printf("Report saved to %s", *reportPath)
	}
}

func processFile(inputPath, outputDir string, depth int, quantStep float64, ae *autoencoder.AutoEncoder, verbose bool) CompressionResult {
	start := time.Now()
	result := CompressionResult{
		File:   inputPath,
		Format: detectFormat(inputPath),
	}

	data, err := os.ReadFile(inputPath)
	if err != nil {
		result.Error = fmt.Sprintf("read failed: %v", err)
		result.Duration = time.Since(start).String()
		return result
	}

	pc, err := parser.Parse(data, result.Format)
	if err != nil {
		result.Error = fmt.Sprintf("parse failed: %v", err)
		result.Duration = time.Since(start).String()
		return result
	}

	result.OriginalSize = int64(len(data))
	result.PointCount = pc.Size()

	bs, err := codec.Encode(pc, depth, quantStep, ae)
	if err != nil {
		result.Error = fmt.Sprintf("encode failed: %v", err)
		result.Duration = time.Since(start).String()
		return result
	}

	result.CompressedSize = int64(len(bs.Encoded))
	result.CompressionRatio = metrics.CompressionRatio(result.OriginalSize, result.CompressedSize)
	result.VoxelCount = len(bs.Voxels)
	result.BitsPerPoint = metrics.BitsPerPoint(result.CompressedSize, result.PointCount)

	outputPath := filepath.Join(outputDir, filepath.Base(inputPath)+".pcc")
	if err := os.WriteFile(outputPath, bs.Encoded, 0644); err != nil {
		result.Error = fmt.Sprintf("write failed: %v", err)
		result.Duration = time.Since(start).String()
		return result
	}

	reconPC, _, err := codec.Decode(bs.Encoded, ae)
	if err == nil {
		result.PSNRXYZ = metrics.PSNRXYZ(pc, reconPC)
		result.PSNRRGB = metrics.PSNRRGB(pc, reconPC)
	}

	result.Duration = time.Since(start).String()

	if verbose {
		log.Printf("[%s] %d points -> %d voxels, ratio=%.2fx, PSNR(XYZ)=%.2f dB, PSNR(RGB)=%.2f dB, %s",
			filepath.Base(inputPath), result.PointCount, result.VoxelCount,
			result.CompressionRatio, result.PSNRXYZ, result.PSNRRGB, result.Duration)
	}

	return result
}

func processDirectory(inputDir, outputDir string, depth int, quantStep float64, ae *autoencoder.AutoEncoder, verbose bool) []CompressionResult {
	var results []CompressionResult

	filepath.WalkDir(inputDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		ext := strings.ToLower(filepath.Ext(path))
		if ext == ".ply" || ext == ".pcd" {
			result := processFile(path, outputDir, depth, quantStep, ae, verbose)
			results = append(results, result)
		}
		return nil
	})

	return results
}

func decompressFile(inputPath, outputDir string, ae *autoencoder.AutoEncoder, verbose bool) error {
	data, err := os.ReadFile(inputPath)
	if err != nil {
		return fmt.Errorf("read failed: %w", err)
	}

	pc, _, err := codec.Decode(data, ae)
	if err != nil {
		return fmt.Errorf("decode failed: %w", err)
	}

	outputPath := filepath.Join(outputDir, strings.TrimSuffix(filepath.Base(inputPath), ".pcc")+"_reconstructed.ply")
	if err := writePLY(pc, outputPath); err != nil {
		return fmt.Errorf("write failed: %w", err)
	}

	if verbose {
		log.Printf("Decompressed %s -> %s (%d points)", inputPath, outputPath, pc.Size())
	}

	return nil
}

func writePLY(pc *pointcloud.PointCloud, path string) error {
	var sb strings.Builder
	sb.WriteString("ply\n")
	sb.WriteString("format ascii 1.0\n")
	sb.WriteString(fmt.Sprintf("element vertex %d\n", pc.Size()))
	sb.WriteString("property float x\n")
	sb.WriteString("property float y\n")
	sb.WriteString("property float z\n")
	sb.WriteString("property uchar red\n")
	sb.WriteString("property uchar green\n")
	sb.WriteString("property uchar blue\n")
	sb.WriteString("end_header\n")
	for _, p := range pc.Points {
		sb.WriteString(fmt.Sprintf("%.6f %.6f %.6f %d %d %d\n", p.X, p.Y, p.Z, p.R, p.G, p.B))
	}
	return os.WriteFile(path, []byte(sb.String()), 0644)
}

func detectFormat(path string) string {
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".ply":
		return "ply"
	case ".pcd":
		return "pcd"
	default:
		return "ply"
	}
}

func generateReport(results []CompressionResult) BatchReport {
	report := BatchReport{
		Results: results,
	}

	var totalRatio, totalPSNR float64
	for _, r := range results {
		report.TotalFiles++
		if r.Error == "" {
			report.SuccessFiles++
			totalRatio += r.CompressionRatio
			totalPSNR += r.PSNRXYZ
			report.TotalOriginalSize += r.OriginalSize
			report.TotalCompressedSize += r.CompressedSize
		} else {
			report.FailedFiles++
		}
	}

	if report.SuccessFiles > 0 {
		report.AvgCompressionRatio = totalRatio / float64(report.SuccessFiles)
		report.AvgPSNR = totalPSNR / float64(report.SuccessFiles)
	}

	return report
}

func printReport(report BatchReport) {
	fmt.Println("\n========== Point Cloud Compression Report ==========")
	fmt.Printf("Total Files:     %d\n", report.TotalFiles)
	fmt.Printf("Success:         %d\n", report.SuccessFiles)
	fmt.Printf("Failed:          %d\n", report.FailedFiles)
	fmt.Printf("Avg Ratio:       %.2fx\n", report.AvgCompressionRatio)
	fmt.Printf("Avg PSNR (XYZ):  %.2f dB\n", report.AvgPSNR)
	fmt.Printf("Total Original:  %d bytes\n", report.TotalOriginalSize)
	fmt.Printf("Total Compressed: %d bytes\n", report.TotalCompressedSize)
	fmt.Println()

	for _, r := range report.Results {
		status := "OK"
		if r.Error != "" {
			status = "FAIL"
		}
		fmt.Printf("  [%s] %s\n", status, filepath.Base(r.File))
		if r.Error == "" {
			fmt.Printf("    Points: %d | Voxels: %d | Ratio: %.2fx | PSNR(XYZ): %.2f dB | PSNR(RGB): %.2f dB | BPP: %.2f | Time: %s\n",
				r.PointCount, r.VoxelCount, r.CompressionRatio, r.PSNRXYZ, r.PSNRRGB, r.BitsPerPoint, r.Duration)
		} else {
			fmt.Printf("    Error: %s\n", r.Error)
		}
	}
	fmt.Println("====================================================")
}
