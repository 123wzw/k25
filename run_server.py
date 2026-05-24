#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server import FLServer
import argparse


def main():
    parser = argparse.ArgumentParser(description='Start Federated Learning Server')
    parser.add_argument('--host', type=str, default='localhost', help='Server host')
    parser.add_argument('--port', type=int, default=50051, help='Server port')
    parser.add_argument('--workers', type=int, default=10, help='Number of worker threads')
    args = parser.parse_args()

    print("=" * 50)
    print("  Federated Learning Aggregation Server")
    print("=" * 50)
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Workers: {args.workers}")
    print("=" * 50)
    print("Press Ctrl+C to stop the server")
    print()

    server = FLServer(host=args.host, port=args.port)
    server.start(max_workers=args.workers)
    
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("\nServer shutdown requested by user")
    finally:
        server.stop()
        print("Server stopped")


if __name__ == '__main__':
    main()
