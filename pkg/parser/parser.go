package parser

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/pointcloud-codec/pkg/pointcloud"
)

func Parse(data []byte, format string) (*pointcloud.PointCloud, error) {
	switch strings.ToLower(format) {
	case "ply":
		return ParsePLY(data)
	case "pcd":
		return ParsePCD(data)
	default:
		return nil, fmt.Errorf("unsupported format: %s", format)
	}
}

func ParsePLY(data []byte) (*pointcloud.PointCloud, error) {
	reader := bufio.NewReader(strings.NewReader(string(data)))
	line, _ := reader.ReadString('\n')
	line = strings.TrimSpace(line)
	if line != "ply" {
		return nil, fmt.Errorf("not a valid PLY file")
	}

	vertexCount := 0
	hasX, hasY, hasZ := false, false, false
	hasR, hasG, hasB := false, false, false
	xIdx, yIdx, zIdx, rIdx, gIdx, bIdx := -1, -1, -1, -1, -1, -1
	propertyCount := 0
	propertyTypes := []string{}

	for {
		line, err := reader.ReadString('\n')
		if err != nil {
			return nil, fmt.Errorf("unexpected end of PLY header")
		}
		line = strings.TrimSpace(line)
		fields := strings.Fields(line)

		if len(fields) > 0 && fields[0] == "property" {
			if len(fields) >= 3 && fields[1] != "list" {
				propType := fields[1]
				propName := fields[2]
				propertyTypes = append(propertyTypes, propType)
				switch propName {
				case "x":
					hasX, xIdx = true, propertyCount
				case "y":
					hasY, yIdx = true, propertyCount
				case "z":
					hasZ, zIdx = true, propertyCount
				case "red":
					hasR, rIdx = true, propertyCount
				case "green":
					hasG, gIdx = true, propertyCount
				case "blue":
					hasB, bIdx = true, propertyCount
				}
				propertyCount++
			} else if len(fields) >= 5 && fields[1] == "list" {
				propertyTypes = append(propertyTypes, "list")
				propertyCount++
			}
		}

		if len(fields) >= 3 && fields[0] == "element" && fields[1] == "vertex" {
			vertexCount, _ = strconv.Atoi(fields[2])
		}

		if line == "end_header" {
			break
		}
	}

	if !hasX || !hasY || !hasZ {
		return nil, fmt.Errorf("PLY file missing xyz coordinates")
	}

	points := make([]pointcloud.Point, 0, vertexCount)
	for i := 0; i < vertexCount; i++ {
		line, err := reader.ReadString('\n')
		if err != nil && err != io.EOF {
			break
		}
		line = strings.TrimSpace(line)
		fields := strings.Fields(line)
		if len(fields) < propertyCount {
			continue
		}

		var p pointcloud.Point
		if xIdx >= 0 && xIdx < len(fields) {
			p.X, _ = strconv.ParseFloat(fields[xIdx], 64)
		}
		if yIdx >= 0 && yIdx < len(fields) {
			p.Y, _ = strconv.ParseFloat(fields[yIdx], 64)
		}
		if zIdx >= 0 && zIdx < len(fields) {
			p.Z, _ = strconv.ParseFloat(fields[zIdx], 64)
		}
		if rIdx >= 0 && rIdx < len(fields) {
			if propertyTypes[rIdx] == "uchar" || propertyTypes[rIdx] == "uint8" {
				v, _ := strconv.Atoi(fields[rIdx])
				p.R = uint8(v)
			} else {
				v, _ := strconv.ParseFloat(fields[rIdx], 64)
				p.R = uint8(v)
			}
		}
		if gIdx >= 0 && gIdx < len(fields) {
			if propertyTypes[gIdx] == "uchar" || propertyTypes[gIdx] == "uint8" {
				v, _ := strconv.Atoi(fields[gIdx])
				p.G = uint8(v)
			} else {
				v, _ := strconv.ParseFloat(fields[gIdx], 64)
				p.G = uint8(v)
			}
		}
		if bIdx >= 0 && bIdx < len(fields) {
			if propertyTypes[bIdx] == "uchar" || propertyTypes[bIdx] == "uint8" {
				v, _ := strconv.Atoi(fields[bIdx])
				p.B = uint8(v)
			} else {
				v, _ := strconv.ParseFloat(fields[bIdx], 64)
				p.B = uint8(v)
			}
		}
		points = append(points, p)
	}

	if !hasR || !hasG || !hasB {
		for i := range points {
			points[i].R = 128
			points[i].G = 128
			points[i].B = 128
		}
	}

	return pointcloud.NewPointCloud(points), nil
}

func ParsePCD(data []byte) (*pointcloud.PointCloud, error) {
	reader := bufio.NewReader(strings.NewReader(string(data)))
	version := ""
	vertexCount := 0
	hasX, hasY, hasZ := false, false, false
	hasR, hasG, hasB := false, false, false
	xIdx, yIdx, zIdx, rIdx, gIdx, bIdx := -1, -1, -1, -1, -1, -1
	propertyCount := 0
	dataType := "ascii"

	for {
		line, err := reader.ReadString('\n')
		if err != nil && err != io.EOF {
			return nil, fmt.Errorf("unexpected end of PCD header")
		}
		line = strings.TrimSpace(line)
		fields := strings.Fields(line)

		if len(fields) == 0 {
			if err == io.EOF {
				break
			}
			continue
		}

		switch fields[0] {
		case "VERSION":
			if len(fields) >= 2 {
				version = fields[1]
			}
		case "FIELDS":
			for i, f := range fields[1:] {
				switch f {
				case "x":
					hasX, xIdx = true, i
				case "y":
					hasY, yIdx = true, i
				case "z":
					hasZ, zIdx = true, i
				case "r", "rgb":
					hasR, rIdx = true, i
				case "g":
					hasG, gIdx = true, i
				case "b":
					hasB, bIdx = true, i
				}
				propertyCount++
			}
		case "SIZE":
		case "TYPE":
		case "COUNT":
		case "WIDTH":
		case "HEIGHT":
		case "VIEWPOINT":
		case "POINTS":
			if len(fields) >= 2 {
				vertexCount, _ = strconv.Atoi(fields[1])
			}
		case "DATA":
			if len(fields) >= 2 {
				dataType = strings.ToLower(fields[1])
			}
		}

		if line == "" && version != "" {
			break
		}

		if err == io.EOF {
			break
		}
	}

	if !hasX || !hasY || !hasZ {
		return nil, fmt.Errorf("PCD file missing xyz coordinates")
	}

	points := make([]pointcloud.Point, 0, vertexCount)

	if dataType == "ascii" {
		for i := 0; i < vertexCount; i++ {
			line, err := reader.ReadString('\n')
			if err != nil && err != io.EOF {
				break
			}
			line = strings.TrimSpace(line)
			fields := strings.Fields(line)
			if len(fields) < propertyCount {
				continue
			}

			var p pointcloud.Point
			if xIdx >= 0 && xIdx < len(fields) {
				p.X, _ = strconv.ParseFloat(fields[xIdx], 64)
			}
			if yIdx >= 0 && yIdx < len(fields) {
				p.Y, _ = strconv.ParseFloat(fields[yIdx], 64)
			}
			if zIdx >= 0 && zIdx < len(fields) {
				p.Z, _ = strconv.ParseFloat(fields[zIdx], 64)
			}
			if rIdx >= 0 && rIdx < len(fields) {
				if hasG && hasB {
					v, _ := strconv.ParseFloat(fields[rIdx], 64)
					p.R = uint8(v)
				} else {
					val, _ := strconv.ParseFloat(fields[rIdx], 64)
					packed := uint32(val)
					p.R = uint8((packed >> 16) & 0xFF)
					p.G = uint8((packed >> 8) & 0xFF)
					p.B = uint8(packed & 0xFF)
				}
			}
			if gIdx >= 0 && gIdx < len(fields) {
				v, _ := strconv.ParseFloat(fields[gIdx], 64)
				p.G = uint8(v)
			}
			if bIdx >= 0 && bIdx < len(fields) {
				v, _ := strconv.ParseFloat(fields[bIdx], 64)
				p.B = uint8(v)
			}
			points = append(points, p)
		}
	} else {
		return nil, fmt.Errorf("binary PCD not yet supported, use ascii format")
	}

	if !hasR {
		for i := range points {
			points[i].R = 128
			points[i].G = 128
			points[i].B = 128
		}
	}

	return pointcloud.NewPointCloud(points), nil
}
