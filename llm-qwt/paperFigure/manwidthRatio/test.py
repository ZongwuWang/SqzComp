

block_size = 64
M = 4
K = 8 * block_size
int8_blocks = 8
ratio = 1 /2 - 5 / (4 * block_size) - (block_size - 2) / (2 * M * K) * int8_blocks

print(ratio, int8_blocks / (M * K / block_size))

enc_bits = 4 * 32 * block_size + 10 * 32 + 4 * block_size * int8_blocks - 8 * int8_blocks
print((M * K * 8 - enc_bits) / (M * K * 8))