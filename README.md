# 🧊 Voxel Engine - 3D World Generator

A complete voxel engine featuring procedural terrain generation, optimized rendering, and Minecraft-style world building.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![OpenGL](https://img.shields.io/badge/OpenGL-3.0+-green.svg)

## ✨ Features

### 🌍 World Generation
- **Perlin Noise Terrain** - Natural-looking landscapes
- **Multi-octave Noise** - Hills, mountains, and valleys
- **Biome System** - 7 different biomes (Plains, Forest, Desert, Mountains, Ocean, Snow, Jungle)
- **Cave Generation** - 3D Perlin noise cave systems
- **Tree Generation** - Procedural tree placement
- **Ore Distribution** - Diamond, gold, iron, and coal ores

### 🎨 Rendering
- **Greedy Meshing** - Optimized mesh generation
- **Chunk System** - 16x16x16 block chunks
- **Frustum Culling** - Only render visible chunks
- **Face Culling** - Skip hidden faces
- **Distance Fog** - Atmospheric depth
- **Smooth Shading** - Face-based lighting

### 🎮 Gameplay
- **First-Person Camera** - Free-look controls
- **Infinite World** - Dynamic chunk loading
- **16 Block Types** - Grass, stone, ores, water, etc.
- **Transparent Blocks** - Water and glass
- **60 FPS Target** - Optimized performance

## 🚀 Installation

```bash
pip install -r requirements.txt
python voxel_engine.py
```

## 🎮 Controls

- **WASD** - Move horizontally
- **Space** - Move up
- **Shift** - Move down
- **Mouse** - Look around
- **ESC** - Exit

## 🧮 Technical Details

### Greedy Meshing Algorithm
Combines adjacent faces of same-color blocks into larger quads:
- Reduces vertex count by 80-90%
- Significantly improves FPS
- O(n²) per chunk slice

### Chunk Management
- Lazy generation: chunks created on-demand
- Mesh caching: regenerate only when modified
- LOD system ready for expansion

### Terrain Generation
```python
height = base_noise * 20 + hills * 10 + mountains * 40
```

Multiple noise octaves create realistic terrain:
1. **Base terrain** (scale: 0.01) - General shape
2. **Hills** (scale: 0.02) - Medium features
3. **Mountains** (scale: 0.005) - Large features

### Biome System
Based on temperature and humidity noise:
- Temperature < -0.3 → Snow
- Hot + Dry → Desert
- Hot + Humid → Jungle
- Moderate → Plains/Forest
- Variable → Mountains

## 📊 Performance

| Render Distance | Chunks Loaded | FPS (avg) |
|-----------------|---------------|-----------|
| 4 chunks        | ~100          | 60+       |
| 6 chunks        | ~200          | 45-60     |
| 8 chunks        | ~350          | 30-45     |

Tested on: i5-10400, GTX 1660, 16GB RAM

## 🛠️ Architecture

```
VoxelEngine
├── World - Manages chunks and terrain generation
│   ├── Chunk - 16³ voxel container
│   │   ├── Block data
│   │   └── Mesh generation (greedy meshing)
│   └── Terrain generator (Perlin noise)
├── Camera - First-person controls
└── Renderer - OpenGL rendering
```

## 🎯 Future Enhancements

- [ ] Block placement/destruction
- [ ] Lighting system (sunlight + torches)
- [ ] Water physics
- [ ] Multiplayer support
- [ ] Save/load worlds
- [ ] Texture atlas
- [ ] Ambient occlusion
- [ ] Dynamic shadows

## 📚 Algorithms Implemented

1. **Greedy Meshing** - Mesh optimization
2. **Perlin Noise** - Terrain generation
3. **3D Simplex Noise** - Cave generation
4. **Chunk Culling** - Frustum optimization
5. **Face Culling** - Hidden surface removal

## 👤 Author

**Chang Yuanhang (常远航)**
- Student ID: PB23000164
- University: University of Science and Technology of China
- Email: cyhang@mail.ustc.edu.cn
- GitHub: [@pillow0705](https://github.com/pillow0705)

## 📄 License

MIT License

## 🙏 Acknowledgments

- Inspired by Minecraft and voxel game engines
- Greedy meshing algorithm from 0fps blog
- Perlin noise implementation by Casey Duncan

---

Built with ❤️ for procedural generation enthusiasts!
