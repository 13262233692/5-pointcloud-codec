package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"time"

	pb "github.com/pointcloud-codec/proto/pointcloud"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

func main() {
	serverAddr := flag.String("server", "localhost:50051", "gRPC server address")
	inputPath := flag.String("input", "", "input PLY/PCD file")
	outputPath := flag.String("output", "", "output compressed file (.pcc)")
	decompressPath := flag.String("decompress", "", "decompress a .pcc file to PLY")
	format := flag.String("format", "", "file format (ply/pcd, auto-detected)")
	depth := flag.Int("depth", 8, "octree depth")
	quantStep := flag.Float64("quant", 0.01, "quantization step")
	flag.Parse()

	conn, err := grpc.NewClient(*serverAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		log.Fatalf("connect failed: %v", err)
	}
	defer conn.Close()

	client := pb.NewPointCloudCodecClient(conn)

	if *decompressPath != "" {
		decompressViaGRPC(client, *decompressPath, *outputPath)
		return
	}

	if *inputPath == "" {
		fmt.Fprintln(os.Stderr, "Usage: grpc_client -input <file> [options]")
		flag.PrintDefaults()
		os.Exit(1)
	}

	compressViaGRPC(client, *inputPath, *outputPath, *format, *depth, *quantStep)
}

func compressViaGRPC(client pb.PointCloudCodecClient, inputPath, outputPath, format string, depth int, quantStep float64) {
	data, err := os.ReadFile(inputPath)
	if err != nil {
		log.Fatalf("read file failed: %v", err)
	}

	if format == "" {
		if len(data) > 3 && string(data[:3]) == "ply" {
			format = "ply"
		} else {
			format = "pcd"
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	start := time.Now()
	resp, err := client.Compress(ctx, &pb.CompressRequest{
		FileData:         data,
		Format:           format,
		OctreeDepth:      int32(depth),
		QuantizationStep: float32(quantStep),
	})
	if err != nil {
		log.Fatalf("compress RPC failed: %v", err)
	}

	duration := time.Since(start)

	fmt.Printf("Compression Results:\n")
	fmt.Printf("  Original Size:     %d bytes\n", resp.OriginalSize)
	fmt.Printf("  Compressed Size:   %d bytes\n", resp.CompressedSize)
	fmt.Printf("  Compression Ratio: %.2fx\n", resp.CompressionRatio)
	fmt.Printf("  Point Count:       %d\n", resp.PointCount)
	fmt.Printf("  Voxel Count:       %d\n", resp.VoxelCount)
	fmt.Printf("  Duration:          %s\n", duration)

	metricsResp, err := client.GetMetrics(ctx, &pb.MetricsRequest{
		OriginalFileData: data,
		Format:           format,
		Bitstream:        resp.Bitstream,
	})
	if err != nil {
		log.Printf("Warning: get metrics failed: %v", err)
	} else {
		fmt.Printf("\nQuality Metrics:\n")
		fmt.Printf("  PSNR (XYZ):        %.2f dB\n", metricsResp.PsnrXyz)
		fmt.Printf("  PSNR (RGB):        %.2f dB\n", metricsResp.PsnrRgb)
	}

	if outputPath != "" {
		if err := os.WriteFile(outputPath, resp.Bitstream, 0644); err != nil {
			log.Fatalf("write output failed: %v", err)
		}
		log.Printf("Compressed bitstream saved to %s", outputPath)
	}
}

func decompressViaGRPC(client pb.PointCloudCodecClient, inputPath, outputPath string) {
	data, err := os.ReadFile(inputPath)
	if err != nil {
		log.Fatalf("read file failed: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	resp, err := client.Decompress(ctx, &pb.DecompressRequest{
		Bitstream: data,
	})
	if err != nil {
		log.Fatalf("decompress RPC failed: %v", err)
	}

	pc := resp.PointCloud
	fmt.Printf("Decompression Results:\n")
	fmt.Printf("  Point Count: %d\n", len(pc.Points))
	fmt.Printf("  PSNR:        %.2f dB\n", resp.Psnr)

	if outputPath != "" {
		f, err := os.Create(outputPath)
		if err != nil {
			log.Fatalf("create output file failed: %v", err)
		}
		defer f.Close()

		fmt.Fprintf(f, "ply\n")
		fmt.Fprintf(f, "format ascii 1.0\n")
		fmt.Fprintf(f, "element vertex %d\n", len(pc.Points))
		fmt.Fprintf(f, "property float x\n")
		fmt.Fprintf(f, "property float y\n")
		fmt.Fprintf(f, "property float z\n")
		fmt.Fprintf(f, "property uchar red\n")
		fmt.Fprintf(f, "property uchar green\n")
		fmt.Fprintf(f, "property uchar blue\n")
		fmt.Fprintf(f, "end_header\n")

		for _, p := range pc.Points {
			fmt.Fprintf(f, "%.6f %.6f %.6f %d %d %d\n", p.X, p.Y, p.Z, p.R, p.G, p.B)
		}

		log.Printf("Reconstructed point cloud saved to %s", outputPath)
	}

	_ = io.Discard
}
