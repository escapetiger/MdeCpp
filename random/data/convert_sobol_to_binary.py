#!/usr/bin/env python3
"""
Convert sobol.inc to binary data file sobol.dat

Reads the text file with assignments like v[i][j] = value;
and writes them to a binary file in row-major order.
"""

import re
import struct
import sys

def main():
    input_file = "sobol.txt"
    output_file = "sobol.bin"

    # Constants from sobol.h
    kSobolDimMax2 = 1111
    kSobolLogMax = 62

    # Initialize array with zeros
    data = [[0 for _ in range(kSobolLogMax)] for _ in range(kSobolDimMax2)]

    # Parse the input file
    pattern = re.compile(r'v\[(\d+)\]\[(\d+)\]\s*=\s*(\d+);')

    count = 0
    with open(input_file, 'r') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                i = int(match.group(1))
                j = int(match.group(2))
                value = int(match.group(3))
                data[i][j] = value
                count += 1

    print(f"Parsed {count} assignments from {input_file}")

    # Write to binary file in row-major order
    # Each value is int64_t (8 bytes)
    with open(output_file, 'wb') as f:
        for i in range(kSobolDimMax2):
            for j in range(kSobolLogMax):
                # Write as little-endian 64-bit signed integer
                f.write(struct.pack('<q', data[i][j]))

    file_size = kSobolDimMax2 * kSobolLogMax * 8
    print(f"Written {kSobolDimMax2} x {kSobolLogMax} values to {output_file}")
    print(f"File size: {file_size} bytes ({file_size / 1024:.2f} KB)")

if __name__ == '__main__':
    main()
