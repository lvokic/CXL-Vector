#pragma once

namespace cxl_vector::turboquant {

// Pre-computed Lloyd-Max centroids for N(0,1)

inline constexpr float CB_1BIT[2] = {-0.7979f, 0.7979f};

inline constexpr float CB_2BIT[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};

inline constexpr float CB_3BIT[8] = {-2.1520f, -1.3440f, -0.7560f, -0.2451f,
                                     0.2451f,  0.7560f,  1.3440f,  2.1520f};

inline constexpr float CB_4BIT[16] = {-2.7326f, -2.0690f, -1.6180f, -1.2562f,
                                      -0.9423f, -0.6568f, -0.3881f, -0.1284f,
                                      0.1284f,  0.3881f,  0.6568f,  0.9423f,
                                      1.2562f,  1.6180f,  2.0690f,  2.7326f};

inline constexpr float CB_5BIT[32] = {
    -1.9956f, -1.7900f, -1.6107f, -1.4493f, -1.3010f, -1.1631f, -1.0334f,
    -0.9104f, -0.7928f, -0.6795f, -0.5697f, -0.4626f, -0.3576f, -0.2543f,
    -0.1520f, -0.0506f, 0.0506f,  0.1520f,  0.2543f,  0.3576f,  0.4626f,
    0.5697f,  0.6795f,  0.7928f,  0.9104f,  1.0334f,  1.1631f,  1.3010f,
    1.4493f,  1.6107f,  1.7900f,  1.9956f};

inline const float *get_codebook(int bits) {
  switch (bits) {
  case 1:
    return CB_1BIT;
  case 2:
    return CB_2BIT;
  case 3:
    return CB_3BIT;
  case 4:
    return CB_4BIT;
  case 5:
    return CB_5BIT;
  default:
    return nullptr;
  }
}

} // namespace cxl_vector::turboquant
