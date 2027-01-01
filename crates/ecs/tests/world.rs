use ecs::{AccessError::*, Component, World};

#[derive(Component, Debug, PartialEq)]
#[component(soa(f32, 3))]
struct Position([f32; 3]);
#[derive(Component, Debug, PartialEq)]
#[component(soa(f32, 3))]
struct Velocity([f32; 3]);
#[derive(Component)]
struct Collider(f32);
#[derive(Component)]
struct Health(u16);
#[derive(Component)]
#[component(sparse)]
struct Poison(u16);
#[derive(Component)]
#[component(sparse)]
struct Immune;

#[test]
fn room() {
    let mut w = World::new();
    let actor = w.spawn((
        Position([1., 0., 2.]),
        Velocity([60., 0., -30.]),
        Collider(0.5),
    ));
    let shot = w.spawn((Position([0., 1., 0.]), Velocity([0., 30., -120.])));
    let wall = w.spawn((Position([4., 0., -3.]), Collider(2.)));
    let layout = |w: &mut World| {
        let mut rows = vec![];
        w.query::<(&Position,)>()
            .unwrap()
            .batches(|ids, p| rows.push((ids.to_vec(), p.map(|x| x.as_ptr()))));
        rows
    };
    let before = layout(&mut w);
    w.insert(actor, Poison(1)).unwrap();
    assert_eq!(layout(&mut w), before);
    let mut moved = vec![];
    w.query::<(&mut Position, &Velocity)>().unwrap().batches(
        |ids, p: [&mut [f32]; 3], v: [&[f32]; 3]| {
            moved.extend_from_slice(ids);
            for (x, dx) in p.into_iter().zip(v) {
                assert_eq!(x.len(), ids.len());
                assert_eq!(dx.len(), ids.len());
                for (x, dx) in x.iter_mut().zip(dx) {
                    *x += dx / 60.
                }
            }
        },
    );
    assert_eq!(moved, [actor, shot]);
    let mut spheres = vec![];
    w.query::<(&Position, &Collider)>()
        .unwrap()
        .batches(|ids, p, c| {
            for (i, &id) in ids.iter().enumerate() {
                spheres.push((id, p.map(|v| v[i]), c[i].0))
            }
        });
    assert_eq!(
        spheres,
        [(actor, [2., 0., 1.5], 0.5), (wall, [4., 0., -3.], 2.)]
    );
    assert_eq!(w.read::<Position>(shot).unwrap().0, [0., 1.5, -2.]);
    w.remove::<Poison>(actor).unwrap();
    assert_eq!(layout(&mut w), before);
    w.insert(actor, Poison(1)).unwrap();
    w.insert(actor, Health(10)).unwrap();
    w.insert(wall, Health(20)).unwrap();
    w.insert(wall, Poison(2)).unwrap();
    w.insert(wall, Immune).unwrap();
    w.query::<(&mut Health, &mut Poison)>()
        .unwrap()
        .with::<Collider>()
        .without::<Immune>()
        .each(|id, h, p| {
            assert_eq!(id, actor);
            h.0 -= 1;
            p.0 -= 1;
        });
    assert_eq!(w.read::<Health>(actor).unwrap().0, 9);
    assert_eq!(w.remove::<Poison>(actor).unwrap().0, 0);
    assert_eq!(w.read::<Poison>(wall).unwrap().0, 2);
    let v = w.remove::<Velocity>(actor).unwrap();
    assert_eq!(w.read::<Velocity>(actor), Err(MissingComponent));
    assert_eq!(w.set(actor, Velocity([0.; 3])), Err(MissingComponent));
    w.insert(actor, v).unwrap();
    w.remove::<Position>(actor).unwrap();
    assert_eq!(w.read::<Velocity>(actor).unwrap().0, [60., 0., -30.]);
    w.despawn(wall).unwrap();
    let new = w.spawn(());
    assert_ne!(new, wall);
    assert!(matches!(w.read::<Poison>(new), Err(MissingComponent)));
    assert_eq!(w.read::<Position>(wall), Err(StaleEntity));
    assert_eq!(w.insert(wall, Immune), Err(StaleEntity));
    assert_eq!(w.despawn(wall), Err(StaleEntity));
}

#[test]
fn access() {
    let mut w = World::new();
    assert!(matches!(
        w.query::<(&mut Health, &Health)>(),
        Err(ConflictingAccess)
    ));
    assert!(matches!(
        w.query::<(&mut Poison, &mut Poison)>(),
        Err(ConflictingAccess)
    ));
    w.query::<(&Health,)>().unwrap().batches(|_, _| panic!());
    let id = w.spawn((Health(1), Poison(2)));
    w.insert(id, Health(3)).unwrap();
    w.set(id, Poison(4)).unwrap();
    w.query::<(&Health, &Health)>()
        .unwrap()
        .with::<Poison>()
        .each(|_, a, b| assert_eq!(a.0 + b.0, 6));
    w.query::<(&Poison,)>()
        .unwrap()
        .without::<Health>()
        .each(|_, _| panic!());
    w.query::<(&mut Health,)>()
        .unwrap()
        .without::<Velocity>()
        .batches(|_, h| h[0].0 += 1);
    assert_eq!(w.read::<Health>(id).unwrap().0, 4);
}

#[test]
fn mixed_moves() {
    #[derive(Component)]
    struct Name(String);
    let mut w = World::new();
    let ids: Vec<_> = (0..512)
        .map(|i| w.spawn((Name(i.to_string()), Position([i as f32; 3]))))
        .collect();
    for (i, &id) in ids.iter().enumerate() {
        if i % 3 == 0 {
            w.insert(id, Poison(i as u16)).unwrap()
        }
        if i % 2 == 0 {
            w.insert(id, Velocity([2.; 3])).unwrap()
        }
        if i % 5 == 0 {
            w.remove::<Position>(id).unwrap();
        }
        if i % 7 == 0 {
            w.despawn(id).unwrap();
        }
    }
    let mut seen = [false; 512];
    w.query::<(&mut Position, &Name, &Poison)>()
        .unwrap()
        .without::<Velocity>()
        .each(|id, p, n, status| {
            let i = n.0.parse::<usize>().unwrap();
            assert_eq!(ids[i], id);
            assert_eq!(status.0 as usize, i);
            assert!(!std::mem::replace(&mut seen[i], true));
            for x in p {
                *x += 1.
            }
        });
    for (i, &id) in ids.iter().enumerate() {
        let live = i % 7 != 0;
        assert_eq!(seen[i], live && i % 3 == 0 && i % 2 != 0 && i % 5 != 0);
        if live && i % 5 != 0 {
            assert_eq!(
                w.read::<Position>(id).unwrap().0,
                [(i + usize::from(seen[i])) as f32; 3]
            );
        }
        if live && i % 2 == 0 {
            assert_eq!(w.remove::<Velocity>(id).unwrap().0, [2.; 3]);
        }
        if live {
            assert_eq!(w.remove::<Name>(id).unwrap().0, i.to_string());
        }
    }
}

#[test]
fn sparse_intersections_and_slot_reuse() {
    #[derive(Component)]
    #[component(sparse)]
    struct Tag(String);
    let mut world = World::new();
    let mut ids = vec![];
    for i in 0..100 {
        let id = world.spawn((Health(i),));
        if i % 2 == 0 {
            world.insert(id, Poison(i)).unwrap();
        }
        if i % 3 == 0 {
            world.insert(id, Tag(i.to_string())).unwrap();
        }
        if i % 5 == 0 {
            world.insert(id, Immune).unwrap();
        }
        ids.push(id);
    }
    for i in (0..100).step_by(7) {
        world.despawn(ids[i]).unwrap();
        let replacement = world.spawn((Health(999),));
        assert_ne!(ids[i], replacement);
        assert!(matches!(
            world.read::<Tag>(replacement),
            Err(MissingComponent)
        ));
    }
    for &id in &ids[1..7] {
        world.insert(id, Collider(1.)).unwrap();
        world.remove::<Collider>(id).unwrap();
    }
    let mut seen = vec![];
    world
        .query::<(&Poison, &Tag, &Health)>()
        .unwrap()
        .without::<Immune>()
        .each(|id, p, t, h| {
            assert_eq!(ids[h.0 as usize], id);
            assert_eq!(p.0, h.0);
            assert_eq!(t.0, h.0.to_string());
            seen.push(h.0);
        });
    seen.sort();
    assert_eq!(
        seen,
        (0..100)
            .filter(|i| i % 6 == 0 && i % 5 != 0 && i % 7 != 0)
            .collect::<Vec<_>>()
    );
}

#[test]
fn multi_row_alignment_and_replacement() {
    #[derive(Component)]
    #[component(soa(f64, 2))]
    struct Pair([f64; 2]);
    let mut w = World::new();
    let a = w.spawn((Health(1), Pair([1., -1.]), Poison(1)));
    let b = w.spawn((Pair([2., -2.]), Health(2)));
    let c = w.spawn((Health(3), Pair([3., -3.])));
    w.despawn(b).unwrap();
    w.set(a, Pair([4., -4.])).unwrap();
    w.insert(a, Health(4)).unwrap();
    let mut count = 0;
    w.query::<(&Pair, &Health)>()
        .unwrap()
        .with::<Health>()
        .batches(|ids, [x, y], h| {
            assert_eq!(ids, [a, c]);
            assert_eq!(x, [4., 3.]);
            assert_eq!(y, [-4., -3.]);
            for (x, h) in x.iter().zip(h) {
                assert_eq!(*x, f64::from(h.0));
            }
            count += 1;
        });
    assert_eq!(count, 1);
    w.remove::<Pair>(a).unwrap();
    w.remove::<Pair>(c).unwrap();
    w.query::<(&Pair,)>().unwrap().batches(|_, _| panic!());
}

#[test]
fn sparse_filters_cross_word_boundaries_and_follow_moved_rows() {
    let mut w = World::new();
    let ids: Vec<_> = (0..193).map(|i| w.spawn((Health(i),))).collect();
    for i in [0, 1, 63, 64, 65, 127, 128, 192] {
        w.insert(ids[i], Poison(i as u16)).unwrap();
    }
    for i in [1, 64, 128] {
        w.insert(ids[i], Immune).unwrap();
    }
    // Exercise the packed driver and the dense scan with the same filters.
    let check = |w: &mut World| {
        let expected: Vec<_> = ids
            .iter()
            .copied()
            .filter(|&id| w.read::<Poison>(id).is_ok() && w.read::<Immune>(id).is_err())
            .collect();
        let mut filtered = vec![];
        w.query::<(&Health,)>()
            .unwrap()
            .with::<Poison>()
            .without::<Immune>()
            .each(|id, h| {
                assert_eq!(ids[h.0 as usize], id);
                filtered.push(id);
            });
        let mut packed = vec![];
        w.query::<(&Poison,)>()
            .unwrap()
            .without::<Immune>()
            .each(|id, p| {
                assert_eq!(ids[p.0 as usize], id);
                packed.push(id);
            });
        for actual in [&mut filtered, &mut packed] {
            actual.sort_by_key(|&id| w.read::<Health>(id).unwrap().0);
            assert_eq!(*actual, expected);
        }
        let mut healthy = std::collections::HashSet::new();
        w.query::<(&Health,)>()
            .unwrap()
            .without::<Immune>()
            .each(|id, _| {
                assert!(healthy.insert(id));
            });
        for &id in &ids {
            assert_eq!(
                healthy.contains(&id),
                w.read::<Health>(id).is_ok() && w.read::<Immune>(id).is_err()
            );
        }
    };
    check(&mut w);
    // Move the final sparse entry to row 63 and leave exactly 192 rows.
    w.despawn(ids[63]).unwrap();
    check(&mut w);
    w.insert(ids[64], Collider(2.)).unwrap();
    w.insert(ids[192], Collider(1.)).unwrap();
    w.remove::<Poison>(ids[0]).unwrap();
    check(&mut w);
    w.remove::<Collider>(ids[64]).unwrap();
    w.remove::<Collider>(ids[192]).unwrap();
    w.remove::<Immune>(ids[128]).unwrap();
    check(&mut w);
}

#[test]
fn cached_batches_follow_table_growth_moves_and_access_modes() {
    let mut w = World::new();
    w.query::<(&Position, &Health)>()
        .unwrap()
        .batches(|_, _, _| panic!());
    let a = w.spawn((Health(5), Position([1.; 3])));
    let b = w.spawn((Position([2.; 3]), Health(7), Collider(3.)));
    w.query::<(&mut Position, &Health)>()
        .unwrap()
        .batches(|_, [x, _, _], h| {
            for (x, h) in x.iter_mut().zip(h) {
                *x += f32::from(h.0);
            }
        });
    for round in 0..3 {
        let mut seen = vec![];
        w.query::<(&Position, &Health)>()
            .unwrap()
            .batches(|ids, [x, _, _], h| {
                for (i, &id) in ids.iter().enumerate() {
                    seen.push(id);
                    assert_eq!((x[i], h[i].0), if id == a { (6., 5) } else { (9., 7) });
                }
            });
        assert_eq!(seen.len(), 2);
        assert!(seen.contains(&a) && seen.contains(&b));
        let mut marked = vec![];
        w.query::<(&Position, &Health)>()
            .unwrap()
            .with::<Collider>()
            .batches(|ids, _, _| marked.extend_from_slice(ids));
        assert_eq!(marked.len(), if round == 1 { 2 } else { 1 });
        if round == 0 {
            w.insert(a, Collider(1.)).unwrap();
        }
        if round == 1 {
            w.remove::<Collider>(b).unwrap();
        }
    }
    let mut count = 0;
    w.query::<(&Health, &Health)>()
        .unwrap()
        .batches(|ids, h, k| {
            assert!(std::ptr::eq(h, k));
            count += ids.len();
        });
    assert_eq!(count, 2);
}

#[test]
fn batch_edits_match_individual_edits_across_tables() {
    #[derive(Component)]
    struct Name(String);
    let mut w = World::new();
    let ids: Vec<_> = (0..257)
        .map(|i| {
            let e = w.spawn((Health(i), Position([i as f32; 3]), Name(i.to_string())));
            if i % 2 == 0 {
                w.insert(e, Velocity([i as f32; 3])).unwrap();
            }
            if i % 5 == 0 {
                w.insert(e, Poison(i)).unwrap();
            }
            if i % 7 == 0 {
                w.insert(e, Collider(-1.)).unwrap();
            }
            e
        })
        .collect();
    let changed: Vec<_> = (0..257).map(|i| i * 73 % 257).take(200).collect();
    let selected: Vec<_> = changed.iter().map(|&i| ids[i]).collect();
    w.insert_batch(changed.iter().map(|&i| (ids[i], Collider(i as f32))))
        .unwrap();
    for (val, &i) in w.read_many::<Collider>(&selected).zip(&changed) {
        assert_eq!(val.unwrap().0, i as f32);
    }
    w.remove_batch::<Collider>(&selected).unwrap();
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(w.read::<Name>(id).unwrap().0, i.to_string());
        assert_eq!(w.read::<Health>(id).unwrap().0, i as u16);
        assert_eq!(w.read::<Position>(id).unwrap().0, [i as f32; 3]);
        assert_eq!(w.read::<Velocity>(id).is_ok(), i % 2 == 0);
        assert_eq!(
            w.read::<Collider>(id).is_ok(),
            i % 7 == 0 && !changed.contains(&i)
        );
        assert_eq!(
            w.read::<Poison>(id).ok().map(|p| p.0),
            (i % 5 == 0).then_some(i as u16)
        );
    }
    w.remove_batch::<Name>(&selected).unwrap();
    w.insert_batch(selected.iter().map(|&id| (id, Poison(900))))
        .unwrap();
    assert!(
        w.read_many::<Poison>(&selected)
            .all(|p| p.unwrap().0 == 900)
    );
    w.remove_batch::<Poison>(&selected).unwrap();
    assert!(
        w.read_many::<Poison>(&selected)
            .all(|p| matches!(p, Err(MissingComponent)))
    );
}

#[test]
fn batch_errors_precede_edits_and_reads_keep_request_order() {
    let mut w = World::new();
    let a = w.spawn((Health(1), Poison(2)));
    let b = w.spawn(());
    let stale = w.spawn(());
    w.despawn(stale).unwrap();
    w.spawn((Health(9),));
    assert_eq!(
        w.insert_batch([(a, Health(4)), (stale, Health(3))]),
        Err(StaleEntity)
    );
    assert_eq!(
        w.insert_batch([(a, Poison(4)), (a, Poison(5))]),
        Err(DuplicateEntity)
    );
    assert_eq!(w.remove_batch::<Health>(&[a, b]), Err(MissingComponent));
    assert_eq!(w.remove_batch::<Poison>(&[a, stale]), Err(StaleEntity));
    assert_eq!(w.remove_batch::<Health>(&[a, a]), Err(DuplicateEntity));
    let ids = [b, a, stale, a];
    let hp: Vec<_> = w
        .read_many::<Health>(&ids)
        .map(|h| h.map(|h| h.0))
        .collect();
    assert_eq!(hp, [Err(MissingComponent), Ok(1), Err(StaleEntity), Ok(1)]);
    assert_eq!(w.read::<Poison>(a).unwrap().0, 2);
    w.remove_batch::<Health>(&[]).unwrap();
}

#[test]
fn independent_group_keeps_dense_columns_and_follows_entity_moves() {
    use ecs::Group;
    type Effect = Group<Health, Velocity>;
    let mut w = World::new();
    let ids: Vec<_> = (0..130)
        .map(|i| w.spawn((Position([i as f32; 3]),)))
        .collect();
    let layout = |w: &mut World| {
        let mut rows = vec![];
        w.query::<(&Position,)>()
            .unwrap()
            .batches(|ids, p| rows.push((ids.to_vec(), p.map(|x| x.as_ptr()))));
        rows
    };
    let before = layout(&mut w);
    w.insert_batch(
        (0..130)
            .step_by(2)
            .map(|i| (ids[i], Group(Health(i as u16), Velocity([i as f32; 3])))),
    )
    .unwrap();
    w.remove::<Effect>(ids[0]).unwrap();
    assert_eq!(layout(&mut w), before);
    w.insert_batch(ids[31..82].iter().map(|&id| (id, Collider(0.5))))
        .unwrap();
    let mut seen = vec![];
    w.query::<(&mut Effect,)>()
        .unwrap()
        .packed(|table, rows, (hp, [x, y, z])| {
            assert_eq!([hp.len(), x.len(), y.len(), z.len()], [rows.len(); 4]);
            for (i, &row) in rows.iter().enumerate() {
                let id = table[row];
                assert_eq!(id, ids[hp[i].0 as usize]);
                assert_eq!(x[i], f32::from(hp[i].0));
                x[i] += 1.;
                seen.push(id);
            }
        });
    assert_eq!(seen.len(), 64);
    w.remove_batch::<Collider>(&ids[31..82]).unwrap();
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(w.read::<Effect>(id).is_ok(), i > 0 && i % 2 == 0);
        if let Ok((h, v)) = w.read::<Effect>(id) {
            assert_eq!(h.0, i as u16);
            assert_eq!(v.0, [i as f32 + 1., i as f32, i as f32]);
        }
    }
}

#[test]
fn ordered_requests_preserve_duplicates_and_reject_stale_ids() {
    let mut w = World::new();
    let a = w.spawn((Health(1),));
    let b = w.spawn((Health(2), Collider(0.)));
    let c = w.spawn((Health(3),));
    let mut ids = [b, c, a, c];
    w.order_by_storage(&mut ids).unwrap();
    assert_eq!(ids, [a, c, c, b]);
    w.remove::<Collider>(b).unwrap();
    assert_eq!(
        w.read_many::<Health>(&ids)
            .map(|h| h.unwrap().0)
            .collect::<Vec<_>>(),
        [1, 3, 3, 2]
    );
    w.despawn(a).unwrap();
    let original = ids;
    assert_eq!(w.order_by_storage(&mut ids), Err(StaleEntity));
    assert_eq!(ids, original);
}
