def gpu_occupancy(
    threads_per_block: int, registers_per_thread: int, shared_mem_per_block: int,
    max_threads_per_sm: int, max_warps_per_sm: int, max_blocks_per_sm: int,
    max_registers_per_sm: int, max_shared_mem_per_sm: int, warp_size: int = 32,
) -> dict:
    """
    Returns a dict: blocks_per_sm (int), resident_warps (int), occupancy (float).
    """
    # Step 1: Calculate warps per block
    warps_per_block = (threads_per_block + warp_size - 1) // warp_size

    # Step 2: Effective threads per block
    effective_threads = warps_per_block * warp_size

    # Step 3: Calculate limits
    limits = [
        max_blocks_per_sm,
        max_threads_per_sm // effective_threads,
        max_warps_per_sm // warps_per_block
    ]

    # Step 4: Register limit
    if registers_per_thread > 0:
        registers_used = registers_per_thread * effective_threads
        limits.append(max_registers_per_sm // registers_used)

    # Step 5: Shared memory limit
    if shared_mem_per_block > 0:
        limits.append(max_shared_mem_per_sm // shared_mem_per_block)

    # Step 6: Maximum resident blocks
    blocks_per_sm = min(limits)

    # Step 7: Resident warps
    resident_warps = blocks_per_sm * warps_per_block

    # Step 8: Occupancy
    occupancy = resident_warps / max_warps_per_sm

    return {
        "blocks_per_sm": blocks_per_sm,
        "resident_warps": resident_warps,
        "occupancy": float(occupancy)
    }
