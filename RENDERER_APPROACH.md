# Cornerstone renderer approach

**The engine lends snapshot data to the renderer. The renderer determines visibility, records draws and submits the frame.** [Follow one frame from snapshot to presentation](#from-snapshot-to-presentation).

The [ECS snapshot API](crates/ecs/README.md#selective-world-snapshots) and [threaded CPU example](crates/ecs/examples/render_snapshot.rs) exist today. The Rust sketches below describe the agreed renderer design. See the [technical plan](TECHNICAL_PLAN.md#preparing-and-submitting-a-frame) for the Vulkan integration.

## Renderer terminology

| Term | Meaning |
| --- | --- |
| ECS snapshot | A read-only copy of selected entity component system data from one simulation tick. |
| `Model` | A reusable resource containing a mesh, a composition of child models or level-of-detail (LOD) alternatives. |
| `Surface` | A range of indexed geometry paired with a material. A mesh contains one or more surfaces. |
| `Instance` | A child model and its transform relative to its parent. |
| `Renderable` | The ECS component that selects an entity’s root model. The entity supplies its world transform separately. |
| `FrameObject` | A root placement for this frame, with a world transform and an optional offset into the animation pose buffer. |
| `View` | Read-only camera or shadow inputs. Its matrices, viewport and frustum determine projection and culling. |
| Pass | A rendering operation for a view, such as writing shadow depth or drawing opaque surfaces. |
| `Frame` | Renderer-owned storage for one redraw. Views share object and joint buffers. Each view has separate group membership and a blended list. |
| `DrawTable` | A persistent table of opaque and alpha-masked draws for one pass, ordered by pipeline, material and geometry. |
| `DrawEntry` | One potential instanced draw. It identifies a surface, its transform relative to the root and its draw group. |
| `DrawGroup` | A set of entries that always draw the same placements. Their surfaces and local transforms can differ. |
| `Visibility` | The renderer’s result for one view and pass. It holds visible object indices and a range into those indices for each draw group. That range is the group’s **instance span**. |
| Blended draw list | Transparent items sorted back to front for the current view. |

## Before the frame

Models are immutable. An entity selects a root model with `Renderable`. A composite places each child relative to its parent, and an LOD node chooses a child by projected size.

```rust
#[derive(Component, Clone, Copy)]
struct Renderable(ModelHandle);

struct Model {
    bounds: Bounds,
    kind: ModelKind,
}

enum ModelKind {
    Mesh { surfaces: Box<[Surface]>, skin: Option<SkinHandle> },
    Composite(Box<[Instance]>),
    Lod(Box<[Lod]>),
}

struct Surface { primitive: Primitive, material: MaterialHandle }
struct Instance { model: ModelHandle, local: Mat4 }
struct Lod { min_pixels: f32, model: ModelHandle }
```

**At load time**, reject cycles and compose fixed transforms in parent-first order. Keep shared subassemblies and LOD branches in the model graph. Each path to a surface has its own accumulated transform, even when two paths use the same mesh. This costs one draw entry per fixed occurrence of a surface and avoids walking the hierarchy for every object.

Cornerstone adapts Fdnany’s material and geometry grouping into a `DrawTable` for each pass. Order opaque and alpha-masked entries by pipeline, material and geometry. Entries that always draw the same placements share a group.

For each model, record the groups and blended surfaces selected by each LOD branch. Publish these mappings and the table together. Retain each resource version while snapshots or GPU submissions reference it.

```rust
type DrawGroup = usize;

struct DrawTable {
    entries: Box<[DrawEntry]>,
    group_count: usize,
}

struct DrawEntry {
    surface: Surface,
    local: Mat4,      // From surface space to the model root
    group: DrawGroup, // Index into Visibility::spans
}
```

## From snapshot to presentation

```text
Engine     Choose a snapshot → build views → lend batches ──→ snapshot can be exchanged
                                   ↓              ↓
Renderer                      begin_frame → collect → finish_visibility → record → submit_and_present
                                                                            ↑
                                                                    persistent DrawTable
```

### 1. Choose the tick and set up the views

The engine takes the latest complete snapshot and matching animation poses, reusing the last publication if the simulation has no newer tick. Entity world transforms and bounds are already resolved. The engine builds `views` from that tick’s camera and lights. Here `snapshot` holds the selected ECS columns and `poses` holds the matching joint matrices keyed by entity ID.

```rust
enum ViewKind { Camera, Shadow }

struct View {
    kind: ViewKind,
    view_from_world: Mat4,
    projection: Mat4,
    viewport: [u32; 2],
    frustum: Frustum,
}

struct FrameObject {
    world: Mat4,
    pose_offset: Option<u32>,
}
```

The adapter borrows one batch at a time. `WorldTransform` wraps a resolved `Mat4`. `WorldBounds` stores a sphere in four columns. Terrain can supply its own batches through the same `collect` method.

```rust
let mut frame = renderer.begin_frame(&views);

snapshot.query::<(&WorldTransform, &Renderable, &WorldBounds)>()
    .batches(|ids, world, models, bounds| {
        frame.collect(bounds, |i| {
            (models[i].0, world[i].0, poses.for_entity(ids[i]))
        });
    });

// All producers have returned. No snapshot borrows remain.
frame.finish_visibility();   // Pack indices and sort blended items.
frame.record();              // Turn each pass into GPU commands.
frame.submit_and_present();
```

`begin_frame` acquires the presentation image and clears the working arrays of a completed frame slot. It pairs each read-only view with an output for group members and blended items. Model resources, draw tables and group numbering stay fixed through recording.

### 2. Collect visible objects while borrowing each batch

`collect` receives four aligned slices of world-space sphere data (x, y, z, radius) and a callback that reads one placement. Only the adapter handles ECS components and entity IDs. The callback reads a model handle, world matrix and optional pose slice.

**Frustum testing is part of visibility collection.** The renderer tests each root against all views. If any view sees it, the renderer reads its placement once, assigns one frame object index and shares that index across the matching views.

```rust
impl Frame {
    fn collect<'a>(
        &mut self,
        bounds: [&[f32]; 4],
        read: impl Fn(usize) -> (ModelHandle, Mat4, Option<&'a [Mat4]>),
    ) {
        for i in 0..bounds[0].len() {
            let mut hits = self.views.iter().zip(&mut self.outputs)
                .filter(|(view, _)| view.frustum.intersects(bounds, i))
                .peekable();
            if hits.peek().is_none() {
                continue;
            }

            let (model, world, pose) = read(i);
            let pose_offset = pose.map(|joints| {
                let start = u32::try_from(self.joints.len()).unwrap();
                self.joints.extend_from_slice(joints);
                start
            });
            let object = u32::try_from(self.objects.len()).unwrap();
            self.objects.push(FrameObject { world, pose_offset });

            for (view, output) in hits {
                let selected = self.models.select(model, world, view);
                for (pass, group) in selected.groups {
                    output.passes[pass].members[group].push(object);
                }
                for surface in selected.blended {
                    output.blended.push(BlendItem { object, surface, depth: 0.0 });
                }
            }
        }
    }
}
```

`hits` is a lazy iterator. Peeking checks for the first matching view without allocating a list or repeating the test.

`select` uses the view kind to choose passes and projected bounds to choose LODs. It yields each applicable (pass, group) pair once and each blended surface separately. Three fixed surfaces in the same group therefore append just one index. A root mesh uses the entity transform directly. Each child uses `world × accumulated local`.

For example, a tree outside the camera frustum can still cast a shadow. Its index goes into the shadow group alone. A house visible to both views goes into both groups with the same index. The renderer skips `read` entirely for a rock outside both frusta.

Once the last batch returns, the renderer owns all the data it needs. The engine can exchange the snapshot while the renderer packs indices, records commands and runs GPU work.

### 3. Finish visibility for each view and pass

`finish_visibility` concatenates the temporary group members in group order. It records a span for every group, including empty ones. It also sorts each view’s blended items back to front across all batches.

```rust
struct Visibility {
    object_indices: Vec<u32>,
    spans: Vec<std::ops::Range<u32>>,
}

impl Visibility {
    fn pack(&mut self, members: &[Vec<u32>]) {
        self.object_indices.clear();
        self.spans.clear();
        for group in members {
            let start = u32::try_from(self.object_indices.len()).unwrap();
            self.object_indices.extend_from_slice(group);
            let end = u32::try_from(self.object_indices.len()).unwrap();
            self.spans.push(start..end);
        }
    }
}
```

Suppose frame objects 0 and 2 are houses, object 1 is the shadow-only tree and the rock was culled. The camera packs `[0, 2]`. The shadow pass packs `[0, 2, 1]`.

| Group | Camera span | Shadow span |
| --- | --- | --- |
| House | `0..2` | `0..2` |
| Tree | `2..2` | `2..3` |
| Rock | `2..2` | `3..3` |

### 4. Record the draws

`record` stages the frame’s object and joint buffers once. For each opaque or masked pass it binds the view and packed index array, then walks the persistent `DrawTable` in order. Record shadow depth before the camera pass that samples it. Draw blended items after opaque and alpha-masked geometry.

```rust
for entry in &table.entries {
    let span = &visibility.spans[entry.group];
    if !span.is_empty() {
        draw_indexed(entry, span.start, span.end - span.start);
    }
}
```

`draw_indexed` takes the entry, first instance and instance count. For the tree in the shadow pass, the shader reads `object_indices[2]`, fetches frame object 1 and applies `object.world × entry.local`. This costs one span check per table entry even when very few groups are visible.

### 5. Submit and present

`submit_and_present` submits the recorded commands and queues presentation of the acquired image. The GPU frame slot retains its buffers, command resources and referenced asset versions until submission completes. The engine can already be simulating a later tick.

## Worked examples

### 100 houses, three draws

All 100 visible houses have fixed doors, matching winding and the same three opaque surfaces. The house group stores 100 object indices. Its three entries share one span even though other materials separate them in the table.

| Entry | Surface | Local transform | Instance span |
| ---: | --- | --- | --- |
| 1 | Brick walls | Identity | 0..100 |
| 4 | Metal handle | Door × handle | 0..100 |
| 6 | Wooden door | Door | 0..100 |

All three draws reuse the same 100 world matrices. A moving door needs its own placement. Its handle can stay fixed relative to the door. A mirrored house may need a separate group and draw to reverse face culling.

### Different LODs inside the same model

Add a roof with two LODs to each house. For each visible house, add its object index to the fixed group and exactly one roof group.

```rust
let roof = if diameter_px >= 80.0 { detailed } else { simple };
members[house].push(object);
members[roof].push(object);
```

If 12 roofs meet the threshold, the main view issues five draws. The three fixed entries share `0..100`, the detailed roof uses `100..112` and the simplified roof uses `112..200`. That takes 200 indices and only 100 world transforms. A shadow view can select the simplified roof for all 100, leaving the detailed span empty.

Now put the same roof above a porch at half scale. The main roof may project to 100 pixels and the porch roof to 50. Test the bounds using each path’s accumulated transform. Caching one LOD choice per model handle would draw the wrong porch.

### Glass with smoke between two panes

A lantern has an opaque frame, a cutout grille and a glass pane. The frame and grille use the `DrawTable` and write depth for surviving fragments. The glass contributes a separate item per visible placement to the view’s blended list.

| Positive view depth | Blended item | Draw order |
| ---: | --- | ---: |
| 18 m | Far lantern glass | 1 |
| 12 m | Smoke | 2 |
| 6 m | Near lantern glass | 3 |

Even identical glass surfaces cannot batch across the smoke. Compute positive depth from each surface’s bounds centre in a camera looking down −Z. Sort conventional alpha-blended items together, then depth-test against the opaque and masked pass with depth writes disabled.

```rust
for item in &mut blended {
    let world = objects[item.object as usize].world;
    let view_from_surface = view.view_from_world.matmul(world).matmul(item.surface.local);
    item.depth = -view_from_surface.transform_point(item.surface.local_centre)[2];
}
blended.sort_by(|a, b| b.depth.total_cmp(&a.depth));
```

Surface-centre depth is an approximation. Intersecting panes can require different orders at different pixels.

### Two knights, two poses, one body draw

A running knight and an attacking knight share one skinned body surface and skeleton binding. The mesh is in character space. Each frame object selects a range in the same joint buffer. Pack the runner first and the attacker second. With 64 joints each, their offsets are 0 and 64. Joint 7 reads matrix 7 for the runner and 71 for the attacker.

```rust
// Before publication, build one palette per knight in character space.
for j in 0..joints.len() {
    palette[j] = joints[j].matmul(inverse_bind[j]);
}
let sword_world = knight_world.matmul(joints[hand]).matmul(grip);
```

The body shader fetches each matrix at `pose_offset + joint_index`, blends by vertex weight and applies the knight’s world transform. The sword is a separate rigid placement. Its grip is already relative to the hand, so using the skinning matrix would apply an unwanted inverse bind. Use bounds that enclose animated motion so a swinging arm stays visible at the edge of the view.

Animation publishes the per-entity palette slices and sword transforms with the snapshot. During collection the renderer packs the visible palettes and assigns frame-local offsets. If rendering skips a tick, the sword, body and world transform still agree.
