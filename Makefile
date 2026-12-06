.PHONY: all build test vet fmt fmt-check lint tidy cover example clean

all: fmt-check vet build test

build:
	go build ./...

test:
	go test ./...

vet:
	go vet ./...

fmt:
	gofmt -w .

fmt-check:
	@out="$$(gofmt -l .)"; if [ -n "$$out" ]; then echo "gofmt needed:"; echo "$$out"; exit 1; fi

lint:
	golangci-lint run ./...

tidy:
	go mod tidy

cover:
	go test -coverprofile=coverage.out ./...
	go tool cover -html=coverage.out -o coverage.html

example:
	go run ./_examples/quickstart/main.go

clean:
	rm -f coverage.out coverage.html