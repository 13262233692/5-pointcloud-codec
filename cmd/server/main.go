package main

import (
	"flag"
	"fmt"
	"log"
	"net"

	"google.golang.org/grpc"

	pb "github.com/pointcloud-codec/proto/pointcloud"
	"github.com/pointcloud-codec/pkg/autoencoder"
	"github.com/pointcloud-codec/internal/service"
)

func main() {
	port := flag.Int("port", 50051, "gRPC server port")
	weightsPath := flag.String("weights", "", "path to pretrained autoencoder weights (JSON)")
	flag.Parse()

	ae := autoencoder.New()
	if *weightsPath != "" {
		if err := ae.LoadWeights(*weightsPath); err != nil {
			log.Printf("Warning: failed to load weights from %s: %v, using default weights", *weightsPath, err)
		} else {
			log.Printf("Loaded pretrained weights from %s", *weightsPath)
		}
	}

	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", *port))
	if err != nil {
		log.Fatalf("failed to listen: %v", err)
	}

	s := grpc.NewServer()
	codecService := service.NewCodecService(ae)
	pb.RegisterPointCloudCodecServer(s, codecService)

	log.Printf("Point Cloud Codec gRPC server listening on :%d", *port)
	if err := s.Serve(lis); err != nil {
		log.Fatalf("failed to serve: %v", err)
	}
}
