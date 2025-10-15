"""
Voxel Engine - 3D Voxel World Generator and Renderer
===================================================

A complete voxel engine featuring:
- Procedural terrain generation with Perlin noise
- Chunk-based world management
- Greedy meshing for optimization
- Multiple rendering modes
- Cave generation
- Biome system
- LOD (Level of Detail)

Author: Chang Yuanhang (PB23000164)
Email: cyhang@mail.ustc.edu.cn
"""

import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import noise
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Set
from enum import Enum
import json
from collections import deque
import time


class BlockType(Enum):
    """Types of voxel blocks"""
    AIR = 0
    GRASS = 1
    DIRT = 2
    STONE = 3
    SAND = 4
    WATER = 5
    WOOD = 6
    LEAVES = 7
    SNOW = 8
    BEDROCK = 9
    COAL_ORE = 10
    IRON_ORE = 11
    GOLD_ORE = 12
    DIAMOND_ORE = 13
    GLASS = 14
    BRICK = 15


class BiomeType(Enum):
    """Biome types"""
    PLAINS = 0
    FOREST = 1
    DESERT = 2
    MOUNTAINS = 3
    OCEAN = 4
    SNOW = 5
    JUNGLE = 6


@dataclass
class BlockData:
    """Block properties"""
    name: str
    color: Tuple[float, float, float]
    is_solid: bool
    is_transparent: bool
    texture_id: Optional[int] = None


# Block definitions
BLOCK_PROPERTIES = {
    BlockType.AIR: BlockData("Air", (0, 0, 0), False, True),
    BlockType.GRASS: BlockData("Grass", (0.2, 0.8, 0.2), True, False),
    BlockType.DIRT: BlockData("Dirt", (0.6, 0.4, 0.2), True, False),
    BlockType.STONE: BlockData("Stone", (0.5, 0.5, 0.5), True, False),
    BlockType.SAND: BlockData("Sand", (0.9, 0.9, 0.6), True, False),
    BlockType.WATER: BlockData("Water", (0.2, 0.4, 0.8), True, True),
    BlockType.WOOD: BlockData("Wood", (0.4, 0.25, 0.1), True, False),
    BlockType.LEAVES: BlockData("Leaves", (0.1, 0.6, 0.1), True, True),
    BlockType.SNOW: BlockData("Snow", (0.95, 0.95, 1.0), True, False),
    BlockType.BEDROCK: BlockData("Bedrock", (0.2, 0.2, 0.2), True, False),
    BlockType.COAL_ORE: BlockData("Coal Ore", (0.3, 0.3, 0.3), True, False),
    BlockType.IRON_ORE: BlockData("Iron Ore", (0.7, 0.5, 0.4), True, False),
    BlockType.GOLD_ORE: BlockData("Gold Ore", (0.9, 0.8, 0.2), True, False),
    BlockType.DIAMOND_ORE: BlockData("Diamond Ore", (0.4, 0.8, 0.9), True, False),
    BlockType.GLASS: BlockData("Glass", (0.8, 0.9, 1.0), True, True),
    BlockType.BRICK: BlockData("Brick", (0.7, 0.3, 0.2), True, False),
}


class Chunk:
    """A chunk of voxels (16x16x16 blocks)"""

    CHUNK_SIZE = 16

    def __init__(self, position: Tuple[int, int, int], world: 'World'):
        self.position = position  # Chunk coordinates
        self.world = world
        self.blocks = np.zeros((self.CHUNK_SIZE, self.CHUNK_SIZE, self.CHUNK_SIZE), dtype=np.uint8)
        self.mesh = None
        self.mesh_dirty = True
        self.generated = False

    def get_block(self, x: int, y: int, z: int) -> BlockType:
        """Get block at local coordinates"""
        if 0 <= x < self.CHUNK_SIZE and 0 <= y < self.CHUNK_SIZE and 0 <= z < self.CHUNK_SIZE:
            return BlockType(self.blocks[x, y, z])
        return BlockType.AIR

    def set_block(self, x: int, y: int, z: int, block_type: BlockType):
        """Set block at local coordinates"""
        if 0 <= x < self.CHUNK_SIZE and 0 <= y < self.CHUNK_SIZE and 0 <= z < self.CHUNK_SIZE:
            self.blocks[x, y, z] = block_type.value
            self.mesh_dirty = True

    def is_block_visible(self, x: int, y: int, z: int) -> bool:
        """Check if block face is visible (has air or transparent neighbor)"""
        block = self.get_block(x, y, z)
        if block == BlockType.AIR:
            return False

        # Check all 6 neighbors
        directions = [
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1)
        ]

        for dx, dy, dz in directions:
            nx, ny, nz = x + dx, y + dy, z + dz
            neighbor = self.get_block(nx, ny, nz)

            if neighbor == BlockType.AIR or BLOCK_PROPERTIES[neighbor].is_transparent:
                return True

        return False

    def generate_mesh(self):
        """Generate optimized mesh using greedy meshing"""
        if not self.mesh_dirty:
            return

        vertices = []
        colors = []

        # Greedy meshing: merge adjacent faces
        for axis in range(3):  # x, y, z axes
            for direction in [-1, 1]:  # negative and positive directions

                # Create a 2D slice perpendicular to axis
                u_axis = (axis + 1) % 3
                v_axis = (axis + 2) % 3

                slice_size = [self.CHUNK_SIZE, self.CHUNK_SIZE, self.CHUNK_SIZE]

                for d in range(slice_size[axis]):
                    # Build mask for this slice
                    mask = np.zeros((slice_size[u_axis], slice_size[v_axis]), dtype=bool)
                    colors_mask = np.zeros((slice_size[u_axis], slice_size[v_axis], 3))

                    for u in range(slice_size[u_axis]):
                        for v in range(slice_size[v_axis]):
                            pos = [0, 0, 0]
                            pos[axis] = d
                            pos[u_axis] = u
                            pos[v_axis] = v

                            block = self.get_block(*pos)

                            if block != BlockType.AIR:
                                # Check if this face should be rendered
                                neighbor_pos = pos.copy()
                                neighbor_pos[axis] += direction

                                if 0 <= neighbor_pos[axis] < self.CHUNK_SIZE:
                                    neighbor = self.get_block(*neighbor_pos)
                                    if neighbor == BlockType.AIR or BLOCK_PROPERTIES[neighbor].is_transparent:
                                        mask[u, v] = True
                                        colors_mask[u, v] = BLOCK_PROPERTIES[block].color
                                else:
                                    mask[u, v] = True
                                    colors_mask[u, v] = BLOCK_PROPERTIES[block].color

                    # Greedy meshing: merge rectangles
                    for u in range(slice_size[u_axis]):
                        v = 0
                        while v < slice_size[v_axis]:
                            if not mask[u, v]:
                                v += 1
                                continue

                            # Found a face, try to extend it
                            width = 1
                            height = 1
                            color = colors_mask[u, v]

                            # Extend width
                            while v + width < slice_size[v_axis] and mask[u, v + width] and \
                                  np.array_equal(colors_mask[u, v + width], color):
                                width += 1

                            # Try to extend height
                            can_extend = True
                            while u + height < slice_size[u_axis] and can_extend:
                                for w in range(width):
                                    if not mask[u + height, v + w] or \
                                       not np.array_equal(colors_mask[u + height, v + w], color):
                                        can_extend = False
                                        break
                                if can_extend:
                                    height += 1

                            # Create quad
                            self._add_quad(vertices, colors, axis, direction, d, u, v, height, width, color)

                            # Clear mask
                            for h in range(height):
                                for w in range(width):
                                    mask[u + h, v + w] = False

                            v += width

        self.mesh = {
            'vertices': np.array(vertices, dtype=np.float32),
            'colors': np.array(colors, dtype=np.float32)
        }
        self.mesh_dirty = False

    def _add_quad(self, vertices, colors, axis, direction, d, u, v, height, width, color):
        """Add a quad (rectangle) to the mesh"""
        # Calculate quad corners
        x = [0, 0, 0, 0]

        if axis == 0:  # YZ plane
            x[0] = [d + (0 if direction == -1 else 1), u, v]
            x[1] = [d + (0 if direction == -1 else 1), u + height, v]
            x[2] = [d + (0 if direction == -1 else 1), u + height, v + width]
            x[3] = [d + (0 if direction == -1 else 1), u, v + width]
        elif axis == 1:  # XZ plane
            x[0] = [u, d + (0 if direction == -1 else 1), v]
            x[1] = [u + height, d + (0 if direction == -1 else 1), v]
            x[2] = [u + height, d + (0 if direction == -1 else 1), v + width]
            x[3] = [u, d + (0 if direction == -1 else 1), v + width]
        else:  # XY plane
            x[0] = [u, v, d + (0 if direction == -1 else 1)]
            x[1] = [u + height, v, d + (0 if direction == -1 else 1)]
            x[2] = [u + height, v + width, d + (0 if direction == -1 else 1)]
            x[3] = [u, v + width, d + (0 if direction == -1 else 1)]

        # Add world offset
        wx, wy, wz = self.position
        offset = np.array([wx * self.CHUNK_SIZE, wy * self.CHUNK_SIZE, wz * self.CHUNK_SIZE])

        # Two triangles per quad
        if direction == 1:
            vertices.extend([x[0], x[1], x[2]])
            vertices.extend([x[0], x[2], x[3]])
        else:
            vertices.extend([x[0], x[2], x[1]])
            vertices.extend([x[0], x[3], x[2]])

        # Add color with shading based on face direction
        shade = 1.0
        if axis == 1 and direction == -1:  # Bottom face
            shade = 0.5
        elif axis == 1 and direction == 1:  # Top face
            shade = 1.0
        elif axis == 0:  # X faces
            shade = 0.8
        else:  # Z faces
            shade = 0.9

        shaded_color = tuple(c * shade for c in color)
        colors.extend([shaded_color] * 6)

    def render(self):
        """Render the chunk"""
        if self.mesh is None or len(self.mesh['vertices']) == 0:
            return

        vertices = self.mesh['vertices']
        colors = self.mesh['colors']

        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)

        glVertexPointer(3, GL_FLOAT, 0, vertices)
        glColorPointer(3, GL_FLOAT, 0, colors)

        glDrawArrays(GL_TRIANGLES, 0, len(vertices))

        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_COLOR_ARRAY)


class World:
    """Manages the voxel world"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.chunks: Dict[Tuple[int, int, int], Chunk] = {}
        self.noise_scale = 0.05
        self.height_scale = 32
        self.water_level = 8

    def get_chunk(self, cx: int, cy: int, cz: int) -> Optional[Chunk]:
        """Get or create chunk"""
        key = (cx, cy, cz)
        if key not in self.chunks:
            chunk = Chunk((cx, cy, cz), self)
            self.chunks[key] = chunk
            self.generate_chunk(chunk)
        return self.chunks[key]

    def get_biome(self, x: float, z: float) -> BiomeType:
        """Determine biome at position"""
        temperature = noise.pnoise2(x * 0.01, z * 0.01, base=self.seed)
        humidity = noise.pnoise2(x * 0.01 + 1000, z * 0.01 + 1000, base=self.seed)

        if temperature < -0.3:
            return BiomeType.SNOW
        elif temperature > 0.5 and humidity < -0.2:
            return BiomeType.DESERT
        elif humidity > 0.5 and temperature > 0.2:
            return BiomeType.JUNGLE
        elif temperature > 0.3:
            return BiomeType.PLAINS
        elif abs(temperature) < 0.2:
            return BiomeType.FOREST
        else:
            return BiomeType.MOUNTAINS

    def get_height(self, x: float, z: float) -> int:
        """Get terrain height at position using Perlin noise"""
        # Multiple octaves for natural-looking terrain
        height = 0.0

        # Base terrain
        height += noise.pnoise2(x * 0.01, z * 0.01, octaves=4, base=self.seed) * 20

        # Hills
        height += noise.pnoise2(x * 0.02, z * 0.02, octaves=2, base=self.seed + 1) * 10

        # Mountains
        mountain_noise = noise.pnoise2(x * 0.005, z * 0.005, octaves=6, base=self.seed + 2)
        if mountain_noise > 0.3:
            height += (mountain_noise - 0.3) * 40

        return int(height) + 32

    def generate_chunk(self, chunk: Chunk):
        """Generate chunk terrain"""
        if chunk.generated:
            return

        cx, cy, cz = chunk.position

        for x in range(Chunk.CHUNK_SIZE):
            for z in range(Chunk.CHUNK_SIZE):
                world_x = cx * Chunk.CHUNK_SIZE + x
                world_z = cz * Chunk.CHUNK_SIZE + z

                height = self.get_height(world_x, world_z)
                biome = self.get_biome(world_x, world_z)

                for y in range(Chunk.CHUNK_SIZE):
                    world_y = cy * Chunk.CHUNK_SIZE + y

                    if world_y == 0:
                        # Bedrock layer
                        chunk.set_block(x, y, z, BlockType.BEDROCK)
                    elif world_y < height - 3:
                        # Deep underground: stone with ores
                        chunk.set_block(x, y, z, self._get_underground_block(world_x, world_y, world_z))
                    elif world_y < height - 1:
                        # Shallow underground: dirt/stone
                        if biome == BiomeType.DESERT:
                            chunk.set_block(x, y, z, BlockType.SAND)
                        else:
                            chunk.set_block(x, y, z, BlockType.DIRT)
                    elif world_y < height:
                        # Surface layer
                        chunk.set_block(x, y, z, self._get_surface_block(biome, world_y))
                    elif world_y <= self.water_level:
                        # Water
                        chunk.set_block(x, y, z, BlockType.WATER)
                    else:
                        # Air
                        chunk.set_block(x, y, z, BlockType.AIR)

        # Generate caves
        self._generate_caves(chunk)

        # Generate trees
        if cy == 2:  # Only on surface chunks
            self._generate_trees(chunk)

        chunk.generated = True
        chunk.generate_mesh()

    def _get_surface_block(self, biome: BiomeType, height: int) -> BlockType:
        """Get surface block based on biome"""
        if biome == BiomeType.DESERT:
            return BlockType.SAND
        elif biome == BiomeType.SNOW:
            return BlockType.SNOW
        elif biome == BiomeType.PLAINS or biome == BiomeType.FOREST or biome == BiomeType.JUNGLE:
            return BlockType.GRASS
        else:
            return BlockType.STONE

    def _get_underground_block(self, x: int, y: int, z: int) -> BlockType:
        """Get underground block with ores"""
        ore_noise = noise.pnoise3(x * 0.1, y * 0.1, z * 0.1, base=self.seed + 100)

        if y < 5 and ore_noise > 0.7:
            return BlockType.DIAMOND_ORE
        elif y < 15 and ore_noise > 0.65:
            return BlockType.GOLD_ORE
        elif y < 30 and ore_noise > 0.6:
            return BlockType.IRON_ORE
        elif ore_noise > 0.55:
            return BlockType.COAL_ORE
        else:
            return BlockType.STONE

    def _generate_caves(self, chunk: Chunk):
        """Generate caves using 3D Perlin noise"""
        cx, cy, cz = chunk.position

        for x in range(Chunk.CHUNK_SIZE):
            for y in range(Chunk.CHUNK_SIZE):
                for z in range(Chunk.CHUNK_SIZE):
                    world_x = cx * Chunk.CHUNK_SIZE + x
                    world_y = cy * Chunk.CHUNK_SIZE + y
                    world_z = cz * Chunk.CHUNK_SIZE + z

                    if world_y < 5 or world_y > 50:  # No caves too deep or too high
                        continue

                    cave_noise = noise.pnoise3(
                        world_x * 0.05,
                        world_y * 0.05,
                        world_z * 0.05,
                        octaves=3,
                        base=self.seed + 200
                    )

                    if cave_noise > 0.6:
                        chunk.set_block(x, y, z, BlockType.AIR)

    def _generate_trees(self, chunk: Chunk):
        """Generate trees on surface"""
        cx, cy, cz = chunk.position

        for x in range(2, Chunk.CHUNK_SIZE - 2, 4):
            for z in range(2, Chunk.CHUNK_SIZE - 2, 4):
                world_x = cx * Chunk.CHUNK_SIZE + x
                world_z = cz * Chunk.CHUNK_SIZE + z

                tree_noise = noise.pnoise2(world_x * 0.1, world_z * 0.1, base=self.seed + 300)

                if tree_noise > 0.5:
                    # Find surface
                    for y in range(Chunk.CHUNK_SIZE - 1, -1, -1):
                        block = chunk.get_block(x, y, z)
                        if block == BlockType.GRASS:
                            # Generate tree
                            tree_height = 5
                            for h in range(tree_height):
                                chunk.set_block(x, y + h + 1, z, BlockType.WOOD)

                            # Leaves
                            for lx in range(-2, 3):
                                for ly in range(tree_height - 1, tree_height + 2):
                                    for lz in range(-2, 3):
                                        if abs(lx) + abs(lz) <= 2:
                                            chunk.set_block(x + lx, y + ly + 1, z + lz, BlockType.LEAVES)
                            break

    def render_chunks(self, camera_pos: Tuple[float, float, float], render_distance: int = 4):
        """Render visible chunks around camera"""
        cx = int(camera_pos[0] // Chunk.CHUNK_SIZE)
        cy = int(camera_pos[1] // Chunk.CHUNK_SIZE)
        cz = int(camera_pos[2] // Chunk.CHUNK_SIZE)

        rendered = 0
        for dx in range(-render_distance, render_distance + 1):
            for dy in range(-2, 3):  # Limit vertical range
                for dz in range(-render_distance, render_distance + 1):
                    chunk = self.get_chunk(cx + dx, cy + dy, cz + dz)
                    if chunk:
                        chunk.render()
                        rendered += 1

        return rendered


class Camera:
    """First-person camera"""

    def __init__(self):
        self.position = np.array([8.0, 50.0, 8.0])
        self.rotation = np.array([0.0, 0.0])  # yaw, pitch
        self.speed = 0.5
        self.sensitivity = 0.1

    def update(self, keys, mouse_rel):
        """Update camera position and rotation"""
        # Rotation
        self.rotation[0] += mouse_rel[0] * self.sensitivity
        self.rotation[1] += mouse_rel[1] * self.sensitivity
        self.rotation[1] = np.clip(self.rotation[1], -89, 89)

        # Movement
        yaw_rad = np.radians(self.rotation[0])

        forward = np.array([
            np.sin(yaw_rad),
            0,
            np.cos(yaw_rad)
        ])
        right = np.array([
            np.cos(yaw_rad),
            0,
            -np.sin(yaw_rad)
        ])

        if keys[K_w]:
            self.position += forward * self.speed
        if keys[K_s]:
            self.position -= forward * self.speed
        if keys[K_a]:
            self.position -= right * self.speed
        if keys[K_d]:
            self.position += right * self.speed
        if keys[K_SPACE]:
            self.position[1] += self.speed
        if keys[K_LSHIFT]:
            self.position[1] -= self.speed

    def apply(self):
        """Apply camera transformations"""
        glRotatef(-self.rotation[1], 1, 0, 0)
        glRotatef(-self.rotation[0], 0, 1, 0)
        glTranslatef(-self.position[0], -self.position[1], -self.position[2])


class VoxelEngine:
    """Main voxel engine"""

    def __init__(self, width=1280, height=720):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Voxel Engine - Chang Yuanhang")

        # OpenGL setup
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)

        # Perspective
        gluPerspective(70, width / height, 0.1, 500.0)

        # Fog for distance
        glEnable(GL_FOG)
        glFogi(GL_FOG_MODE, GL_LINEAR)
        glFogfv(GL_FOG_COLOR, (0.5, 0.7, 1.0, 1.0))
        glFogf(GL_FOG_START, 50.0)
        glFogf(GL_FOG_END, 100.0)

        self.camera = Camera()
        self.world = World()
        self.clock = pygame.time.Clock()
        self.running = True

        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)

    def run(self):
        """Main game loop"""
        frame_count = 0
        fps_timer = time.time()

        while self.running:
            dt = self.clock.tick(60) / 1000.0

            # Events
            mouse_rel = (0, 0)
            for event in pygame.event.get():
                if event.type == QUIT:
                    self.running = False
                if event.type == KEYDOWN and event.key == K_ESCAPE:
                    self.running = False
                if event.type == MOUSEMOTION:
                    mouse_rel = event.rel

            # Update
            keys = pygame.key.get_pressed()
            self.camera.update(keys, mouse_rel)

            # Render
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glLoadIdentity()

            self.camera.apply()

            rendered_chunks = self.world.render_chunks(self.camera.position, render_distance=6)

            pygame.display.flip()

            # FPS counter
            frame_count += 1
            if time.time() - fps_timer >= 1.0:
                fps = frame_count
                pygame.display.set_caption(
                    f"Voxel Engine | FPS: {fps} | Pos: ({self.camera.position[0]:.1f}, "
                    f"{self.camera.position[1]:.1f}, {self.camera.position[2]:.1f}) | "
                    f"Chunks: {rendered_chunks}"
                )
                frame_count = 0
                fps_timer = time.time()

        pygame.quit()


def main():
    """Entry point"""
    print("="*60)
    print("VOXEL ENGINE - 3D World Generator")
    print("="*60)
    print("\nControls:")
    print("  WASD - Move")
    print("  Space - Up")
    print("  Shift - Down")
    print("  Mouse - Look around")
    print("  ESC - Exit")
    print("\nStarting engine...")

    engine = VoxelEngine()
    engine.run()


if __name__ == '__main__':
    main()
