use ecs::{AccessError, Component, Entity, SnapshotLayout, World, WorldSnapshot};

#[derive(Component, Debug, Clone, Copy, PartialEq)]
struct Mesh(u32);
#[derive(Component, Clone, Copy)]
struct Camera;
#[derive(Component)]
struct Inventory(String);
#[derive(Component)]
#[component(soa(i32, 3))]
struct Position([i32; 3]);

fn layout() -> SnapshotLayout {
    SnapshotLayout::new()
        .include::<Position>()
        .include::<Mesh>()
}

fn objects(snapshot: &WorldSnapshot) -> Vec<(Entity, Mesh, [i32; 3])> {
    let mut rows = vec![];
    snapshot
        .query::<(&Mesh, &Position)>()
        .batches(|ids, meshes, [xs, ys, zs]| {
            for len in [meshes.len(), xs.len(), ys.len(), zs.len()] {
                assert_eq!(len, ids.len());
            }
            for (i, &id) in ids.iter().enumerate() {
                rows.push((id, meshes[i], [xs[i], ys[i], zs[i]]));
            }
        });
    rows
}

#[test]
fn selects_union_across_tables_and_queries_intersect() {
    let mut world = World::new();
    let a = world.spawn((Mesh(1), Position([1, 2, 3])));
    let b = world.spawn((Position([4, 5, 6]), Inventory("key".into()), Mesh(2)));
    let c = world.spawn((Camera, Position([7, 8, 9])));
    world.spawn((Inventory("rope".into()),));
    let mut frame = WorldSnapshot::new();
    world.snapshot_into(&layout().include::<Mesh>().include::<Camera>(), &mut frame);
    assert_eq!(frame.len(), 3);
    assert_eq!(
        objects(&frame),
        [(a, Mesh(1), [1, 2, 3]), (b, Mesh(2), [4, 5, 6])]
    );
    let mut cameras = vec![];
    frame
        .query::<(&Camera,)>()
        .batches(|ids, _| cameras.extend_from_slice(ids));
    assert_eq!(cameras, [c]);
    frame
        .query::<(&Inventory,)>()
        .batches(|_, _| panic!("unselected"));
    let mut items = vec![];
    world
        .query::<(&Inventory,)>()
        .unwrap()
        .batches(|_, inv| items.extend(inv.iter().map(|v| v.0.clone())));
    assert_eq!(items, ["key", "rope"]);
}

#[test]
fn reader_keeps_old_rows_while_writer_recycles_slots_and_reorders() {
    let mut world = World::new();
    let a = world.spawn((Mesh(1), Position([1, 2, 3])));
    let b = world.spawn((Position([4, 5, 6]), Mesh(2)));
    let mut old = WorldSnapshot::new();
    world.snapshot_into(&layout(), &mut old);
    let (send, recv) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        recv.recv().unwrap();
        assert_eq!(
            objects(&old),
            [(a, Mesh(1), [1, 2, 3]), (b, Mesh(2), [4, 5, 6])]
        );
    });
    world.despawn(a).unwrap();
    world.set(b, Position([-1, -2, -3])).unwrap();
    let c = world.spawn((Mesh(3), Position([7, 8, 9])));
    assert_ne!(a, c);
    assert_eq!(world.set(a, Mesh(0)), Err(AccessError::StaleEntity));
    let mut fresh = WorldSnapshot::new();
    world.snapshot_into(&layout(), &mut fresh);
    assert_eq!(
        objects(&fresh),
        [(b, Mesh(2), [-1, -2, -3]), (c, Mesh(3), [7, 8, 9])]
    );
    drop(world);
    send.send(()).unwrap();
    reader.join().unwrap();
}

#[test]
fn independent_destinations_reuse_buffers_and_refresh_all_columns() {
    fn addresses(s: &WorldSnapshot) -> Vec<usize> {
        let mut result = vec![];
        s.query::<(&Mesh, &Position)>().batches(|ids, m, p| {
            result.extend([ids.as_ptr() as usize, m.as_ptr() as usize]);
            result.extend(p.map(|axis| axis.as_ptr() as usize));
        });
        result
    }
    fn send_sync<T: Send + Sync>() {}
    send_sync::<WorldSnapshot>();
    let mut world = World::new();
    let mut a = WorldSnapshot::new();
    let mut b = WorldSnapshot::new();
    let id = world.spawn((Mesh(1), Position([1, 2, 3])));
    let layout = layout();
    world.snapshot_into(&layout, &mut a);
    let original = addresses(&a);
    assert_eq!(original.len(), 5);
    world.set(id, Mesh(2)).unwrap();
    world.snapshot_into(&layout, &mut b);
    world.set(id, Mesh(3)).unwrap();
    world.set(id, Position([7, 8, 9])).unwrap();
    world.snapshot_into(&layout, &mut a);
    assert_eq!(addresses(&a), original);
    assert_eq!(objects(&a), [(id, Mesh(3), [7, 8, 9])]);
    assert_eq!(objects(&b), [(id, Mesh(2), [1, 2, 3])]);
}

#[test]
fn layout_changes_empty_tables_and_different_worlds_leave_no_stale_data() {
    let mut world = World::new();
    let mut snapshot = WorldSnapshot::new();
    let id = world.spawn((Mesh(1), Position([1, 2, 3])));
    world.spawn((Mesh(2),));
    world.snapshot_into(&layout(), &mut snapshot);
    assert_eq!(snapshot.len(), 2);
    world.snapshot_into(&SnapshotLayout::new().include::<Position>(), &mut snapshot);
    assert_eq!(snapshot.len(), 1);
    snapshot
        .query::<(&Mesh,)>()
        .batches(|_, _| panic!("stale mesh"));
    world.despawn(id).unwrap();
    world.snapshot_into(&layout(), &mut snapshot);
    assert_eq!(snapshot.len(), 1);
    assert!(objects(&snapshot).is_empty());
    let mut replacement = World::new();
    replacement.spawn((Camera,));
    replacement.snapshot_into(&layout(), &mut snapshot);
    assert!(snapshot.is_empty());
    world.snapshot_into(&SnapshotLayout::new(), &mut snapshot);
    assert!(snapshot.is_empty());
    world.snapshot_into(&layout(), &mut snapshot);
    World::new().snapshot_into(&layout(), &mut snapshot);
    assert!(snapshot.is_empty());
}

#[test]
fn dense_migration_with_unselected_thread_local_and_sparse_components() {
    #[derive(Component)]
    struct Local(std::rc::Rc<u8>);
    #[derive(Component)]
    #[component(sparse)]
    struct Hidden;
    let mut world = World::new();
    let id = world.spawn((Mesh(3), Position([1, 2, 3]), Local(std::rc::Rc::new(4))));
    let mut old = WorldSnapshot::new();
    let mut current = WorldSnapshot::new();
    let layout = layout();
    world.snapshot_into(&layout, &mut old);
    world.insert(id, Hidden).unwrap();
    world.remove::<Mesh>(id).unwrap();
    world.snapshot_into(&layout, &mut current);
    assert_eq!(current.len(), 1);
    assert!(objects(&current).is_empty());
    world.insert(id, Mesh(5)).unwrap();
    world.snapshot_into(&layout, &mut current);
    assert_eq!(*world.read::<Local>(id).unwrap().0, 4);
    assert_eq!(objects(&old), [(id, Mesh(3), [1, 2, 3])]);
    assert_eq!(objects(&current), [(id, Mesh(5), [1, 2, 3])]);
}
