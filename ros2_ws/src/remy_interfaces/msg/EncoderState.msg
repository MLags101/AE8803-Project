std_msgs/Header header
uint64 session
uint64 boot_nonce
uint64 sample_us
uint32 sample_count
# Left then right. Raw two's-complement timer representation.
int32[2] raw_ticks
# Accumulated modulo-2^32 deltas; zero origin for each new session.
int64[2] accumulated_ticks
float64[2] position_rad
float32[2] velocity_rad_s
bool[2] valid
bool time_synchronized
