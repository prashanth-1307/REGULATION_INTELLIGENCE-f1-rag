"""
Virtual Memory & TLB Simulator
Simulates a 32-bit architecture with a 2-level hierarchical page table, 
4KB pages, and an LRU-eviction Translation Lookaside Buffer (TLB).
"""

import collections
import random
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# --- System Architecture Constants ---
PAGE_SIZE = 4096         # 4KB pages
OFFSET_BITS = 12         # 2^12 = 4096
PHYSICAL_FRAMES = 1024   # Limited RAM to simulate page faults

class TLB:
    def __init__(self, size):
        self.size = size
        self.cache = collections.OrderedDict()
        self.hits = 0
        self.misses = 0

    def lookup(self, page_number):
        if page_number in self.cache:
            self.cache.move_to_end(page_number)
            self.hits += 1
            return self.cache[page_number]
        self.misses += 1
        return None

    def insert(self, page_number, frame_number):
        if page_number in self.cache:
            self.cache.move_to_end(page_number)
        else:
            if len(self.cache) >= self.size:
                self.cache.popitem(last=False) # LRU Eviction
            self.cache[page_number] = frame_number

class HierarchicalPageTable:
    def __init__(self):
        self.page_directory = {}
        self.page_faults = 0

    def lookup(self, page_number):
        pdi = (page_number >> 10) & 0x3FF
        pti = page_number & 0x3FF

        if pdi not in self.page_directory or pti not in self.page_directory[pdi]:
            self.page_faults += 1
            return None
        return self.page_directory[pdi][pti]

    def map_page(self, page_number, frame_number):
        pdi = (page_number >> 10) & 0x3FF
        pti = page_number & 0x3FF

        if pdi not in self.page_directory:
            self.page_directory[pdi] = {}
        
        self.page_directory[pdi][pti] = frame_number

class VirtualMemorySimulator:
    def __init__(self, tlb_size):
        self.tlb = TLB(tlb_size)
        self.page_table = HierarchicalPageTable()
        self.free_frames = list(range(PHYSICAL_FRAMES))
        self.allocated_frames = []
        self.next_frame_to_evict = 0 

    def handle_page_fault(self, page_number):
        if self.free_frames:
            frame = self.free_frames.pop(0)
            self.allocated_frames.append(frame)
        else:
            # FIFO physical memory eviction (for simplicity in base simulator)
            frame = self.allocated_frames[self.next_frame_to_evict]
            self.next_frame_to_evict = (self.next_frame_to_evict + 1) % PHYSICAL_FRAMES
        
        self.page_table.map_page(page_number, frame)
        return frame

    def translate_address(self, virtual_address):
        page_number = virtual_address >> OFFSET_BITS
        offset = virtual_address & ((1 << OFFSET_BITS) - 1)

        frame_number = self.tlb.lookup(page_number)
        
        if frame_number is None:
            frame_number = self.page_table.lookup(page_number)
            if frame_number is None:
                frame_number = self.handle_page_fault(page_number)
            self.tlb.insert(page_number, frame_number)

        return (frame_number << OFFSET_BITS) | offset

# --- Experiment Runner & Data Collection ---
def run_simulation():
    print("Initializing Virtual Memory Simulator...")
    
    # Generate simulated memory access stream (with some locality)
    base_addresses = [random.randint(0x1000, 0x500000) for _ in range(50)]
    access_stream = []
    for base in base_addresses:
        # Simulate accessing memory sequentially around a base pointer
        access_stream.extend([base + (i * 4) for i in range(200)])
    
    tlb_sizes = [2, 4, 8, 16, 32, 64, 128]
    hit_rates = []

    print(f"Processing {len(access_stream)} memory accesses...\n")
    print(f"{'TLB Size':<10} | {'Hit Rate (%)':<15} | {'Page Faults':<15}")
    print("-" * 45)

    for size in tlb_sizes:
        sim = VirtualMemorySimulator(size)
        for addr in access_stream:
            sim.translate_address(addr)
        
        total_accesses = sim.tlb.hits + sim.tlb.misses
        hit_rate = (sim.tlb.hits / total_accesses) * 100 if total_accesses > 0 else 0
        hit_rates.append(hit_rate)
        
        print(f"{size:<10} | {hit_rate:<15.2f} | {sim.page_table.page_faults:<15}")

    # Optional: Plot the data if matplotlib is installed
    if MATPLOTLIB_AVAILABLE:
        print("\nMatplotlib detected. Generating TLB Performance Graph...")
        plt.figure(figsize=(8, 5))
        plt.plot(tlb_sizes, hit_rates, marker='o', linestyle='-', color='b')
        plt.title('TLB Size vs. Hit Rate')
        plt.xlabel('TLB Size (Number of Entries)')
        plt.ylabel('TLB Hit Rate (%)')
        plt.grid(True)
        plt.xscale('log', base=2)
        plt.savefig('tlb_performance.png')
        print("Graph saved as 'tlb_performance.png'. Add this to your README!")
    else:
        print("\nTip: Install matplotlib (`pip install matplotlib`) to automatically generate a performance graph.")

if __name__ == "__main__":
    run_simulation()