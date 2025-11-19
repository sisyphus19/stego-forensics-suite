# src/utils/ecc.py
def repeat_encode(bitstring, r=5):
    return "".join(b * r for b in bitstring)

def repeat_decode(bitstring, r=5):
    decoded = []
    for i in range(0, len(bitstring), r):
        chunk = bitstring[i:i+r]
        if len(chunk) < r:
            break
        ones = chunk.count("1")
        decoded.append("1" if ones > r//2 else "0")
    return ''.join(decoded)

def int_to_bits(x, width):
    return format(x, f'0{width}b')

def bits_to_int(bs):
    return int(bs, 2)


# --------------------------
# Hamming(7,4) functions
# --------------------------
def hamming74_encode_4bits(d4):
    """
    d4: 4-bit string, e.g. '1010'
    returns 7-bit codeword string 'c1...c7' (positions 1..7)
    mapping: positions 1,2,4 = parity bits; 3,5,6,7 = data bits
    """
    if len(d4) != 4:
        raise ValueError("hamming encode expects 4 bits")
    d = [int(x) for x in d4]
    # assign data to positions
    c = [0]*8  # 1-indexed
    c[3] = d[0]
    c[5] = d[1]
    c[6] = d[2]
    c[7] = d[3]
    # parity bits
    c[1] = c[3] ^ c[5] ^ c[7]
    c[2] = c[3] ^ c[6] ^ c[7]
    c[4] = c[5] ^ c[6] ^ c[7]
    return ''.join(str(c[i]) for i in range(1,8))

def hamming74_decode_7bits(c7):
    """
    c7: 7-bit codeword string
    returns (decoded_4bits_string, corrected_flag)
    """
    if len(c7) != 7:
        raise ValueError("hamming decode expects 7 bits")
    c = [0]*8
    for i,ch in enumerate(c7, start=1):
        c[i] = int(ch)
    # syndrome bits
    s1 = c[1] ^ c[3] ^ c[5] ^ c[7]
    s2 = c[2] ^ c[3] ^ c[6] ^ c[7]
    s3 = c[4] ^ c[5] ^ c[6] ^ c[7]
    pos = s1 + (s2 << 1) + (s3 << 2)  # position to flip if non-zero
    corrected = False
    if pos != 0 and 1 <= pos <=7:
        c[pos] ^= 1
        corrected = True
    # Extract data bits at positions 3,5,6,7
    d = [c[3], c[5], c[6], c[7]]
    return ''.join(str(x) for x in d), corrected
