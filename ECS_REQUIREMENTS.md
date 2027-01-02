# ECS compatibility requirements for Cornerstone

The ECS must build as a standalone library on stable Rust for Windows x86-64. Cornerstone supplies the update loop, deferred structural changes, hierarchy, SIMD kernels and rendering. Keep the ECS independent of Cornerstone crates.

## Entities and components

- Support spawning, despawning and adding, replacing or removing typed components at runtime. Entity IDs must survive storage moves. Reject stale IDs after despawn, including after slot reuse.
- Support ordinary Rust components in dense tables and sparse storage. Adding or removing a sparse component must leave dense table membership unchanged.
- Support dense numerical components in field-level structure-of-arrays (SoA) layout. Each component type specifies its field count at compile time. The row count varies at runtime. Position and velocity each require three `f32` fields.
- Each numerical component has one identity and lifecycle. Its fields share the table's entity-to-row mapping and move together. Position and velocity can be added and removed independently.

## Access and queries

- Support typed reads and writes by entity ID and iteration over entities matching multiple components. Allow mixed dense and sparse queries with presence and absence filters. Split fields may use borrowed views or value accessors.
- Expose dense query results as contiguous ranges, allowing multiple ranges per query and empty results. Within each range, entity IDs and all requested columns must have equal lengths and matching row order. Visit each matching entity exactly once.
- Borrow ordinary dense components as slices and numerical fields as scalar slices, without copying or transposing. A movement query must provide both views below simultaneously, in XYZ order.

  | Component | Required borrow per range |
  | --- | --- |
  | Position | `[&mut [f32]; 3]` |
  | Velocity | `[&[f32]; 3]` |

- Provide safe Rust access that prevents conflicting borrows and invalidation of live views. Structural changes may require exclusive access after queries finish.

## Compatibility check

See [how Cornerstone would use the proposed ECS](ECS_EXAMPLES.md).

| Entity | Dense components |
| --- | --- |
| Actor | Position, velocity, collider |
| Projectile | Position, velocity |
| Wall | Position, collider |

In the same world, borrow position and velocity columns to move the actor and projectile. Then borrow position and collider columns to read the updated actor and the stationary wall. Adding a sparse status to the actor must preserve both dense layouts.

## Selective snapshots

The [dense snapshot implementation and benchmark](crates/ecs/README.md#selective-world-snapshots) exercise this part of the proposed ECS.

- Let the caller reuse a layout and independently owned destinations with `World::snapshot_into`. Capture the union of selected component types and omit tables with no matches.
- Preserve entity generations, aligned dense slices and split scalar columns. Use the same read-only batch queries on a live world and a snapshot. A published snapshot must remain readable after the world changes or drops.
- Keep threading, publication, buffer counts and GPU resource lifetimes outside the ECS.

**Future optimization only.** The baseline copies every selected column on each capture. If profiling justifies versioned columns, compare each source column with the version last written into that specific destination. A rotating buffer can lag by multiple ticks. Invalidate reuse when the source world, table identity, membership or row order changes, including swap removal and entity slot reuse. Verify incremental copies against full captures under churn and skipped publications.
