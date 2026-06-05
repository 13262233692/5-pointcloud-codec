package service

import (
	"context"
	"fmt"
	"log"

	pb "github.com/pointcloud-codec/proto/pointcloud"
	"github.com/pointcloud-codec/pkg/autoencoder"
	"github.com/pointcloud-codec/pkg/codec"
	"github.com/pointcloud-codec/pkg/metrics"
	"github.com/pointcloud-codec/pkg/parser"
	"github.com/pointcloud-codec/pkg/pointcloud"
)

type CodecService struct {
	pb.UnimplementedPointCloudCodecServer
	ae *autoencoder.AutoEncoder
}

func NewCodecService(ae *autoencoder.AutoEncoder) *CodecService {
	return &CodecService{ae: ae}
}

func (s *CodecService) Compress(ctx context.Context, req *pb.CompressRequest) (*pb.CompressResponse, error) {
	format := req.Format
	if format == "" {
		format = "ply"
	}

	pc, err := parser.Parse(req.FileData, format)
	if err != nil {
		return nil, fmt.Errorf("parse failed: %w", err)
	}

	depth := int(req.OctreeDepth)
	if depth <= 0 || depth > 16 {
		depth = 8
	}

	quantStep := float64(req.QuantizationStep)
	if quantStep <= 0 {
		quantStep = 0.01
	}

	bs, err := codec.Encode(pc, depth, quantStep, s.ae)
	if err != nil {
		return nil, fmt.Errorf("encode failed: %w", err)
	}

	originalSize := int64(len(req.FileData))
	compressedSize := int64(len(bs.Encoded))
	ratio := metrics.CompressionRatio(originalSize, compressedSize)

	return &pb.CompressResponse{
		Bitstream:        bs.Encoded,
		OriginalSize:     originalSize,
		CompressedSize:   compressedSize,
		CompressionRatio: ratio,
		PointCount:       int32(pc.Size()),
		VoxelCount:       int32(len(bs.Voxels)),
	}, nil
}

func (s *CodecService) Decompress(ctx context.Context, req *pb.DecompressRequest) (*pb.DecompressResponse, error) {
	pc, _, err := codec.Decode(req.Bitstream, s.ae)
	if err != nil {
		return nil, fmt.Errorf("decode failed: %w", err)
	}

	return &pb.DecompressResponse{
		PointCloud: convertToProto(pc),
		Psnr:       0,
	}, nil
}

func (s *CodecService) GetMetrics(ctx context.Context, req *pb.MetricsRequest) (*pb.MetricsResponse, error) {
	format := req.Format
	if format == "" {
		format = "ply"
	}

	originalPC, err := parser.Parse(req.OriginalFileData, format)
	if err != nil {
		return nil, fmt.Errorf("parse original failed: %w", err)
	}

	reconstructedPC, _, err := codec.Decode(req.Bitstream, s.ae)
	if err != nil {
		return nil, fmt.Errorf("decode failed: %w", err)
	}

	psnrXYZ := metrics.PSNRXYZ(originalPC, reconstructedPC)
	psnrRGB := metrics.PSNRRGB(originalPC, reconstructedPC)

	originalSize := int64(len(req.OriginalFileData))
	compressedSize := int64(len(req.Bitstream))
	ratio := metrics.CompressionRatio(originalSize, compressedSize)

	log.Printf("Metrics: ratio=%.2f, psnr_xyz=%.2f, psnr_rgb=%.2f", ratio, psnrXYZ, psnrRGB)

	return &pb.MetricsResponse{
		CompressionRatio:       ratio,
		PsnrXyz:                psnrXYZ,
		PsnrRgb:                psnrRGB,
		OriginalSize:           originalSize,
		CompressedSize:         compressedSize,
		OriginalPointCount:     int32(originalPC.Size()),
		ReconstructedPointCount: int32(reconstructedPC.Size()),
	}, nil
}

func convertToProto(pc *pointcloud.PointCloud) *pb.PointCloud {
	proto := &pb.PointCloud{
		Points: make([]*pb.Point3D, len(pc.Points)),
	}
	for i, p := range pc.Points {
		proto.Points[i] = &pb.Point3D{
			X: float32(p.X),
			Y: float32(p.Y),
			Z: float32(p.Z),
			R: uint32(p.R),
			G: uint32(p.G),
			B: uint32(p.B),
		}
	}
	return proto
}
