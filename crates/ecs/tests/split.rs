use ecs::{AccessMode::*, Component, Group, QueryConflict, World, select};
use std::{cell::Cell, rc::Rc, sync::Barrier, thread};

#[derive(Component)]
struct A(i32);
#[derive(Component)]
struct B(i32);
#[derive(Component)]
struct Rate(i32);
#[derive(Component)]
struct Tag;
#[derive(Component)]
struct Local(Rc<Cell<i32>>);
#[derive(Component)]
struct SendOnly(Cell<i32>);
#[derive(Component)]
#[component(soa(i32, 3))]
struct Point([i32; 3]);
#[derive(Component)]
#[component(sparse)]
struct Extra(i32);
#[derive(Component)]
#[component(sparse)]
struct Skip;
type Pair = Group<A, B>;

#[test]
fn live_views_share_reads_but_not_the_world() -> Result<(), QueryConflict> {
    let mut w = World::new();
    let cell = Rc::new(Cell::new(0));
    let mut ids = Vec::new();
    for i in 0..133 {
        let id = w.spawn((A(i), B(3 * i), Rate(2), Local(cell.clone())));
        if i % 3 == 0 {
            w.insert(id, Tag).unwrap();
        }
        ids.push(id);
    }
    let (mut left, mut right, mut local) = w.split_queries((
        select::<(&mut A, &Rate)>(),
        select::<(&mut B, &Rate)>(),
        select::<(&Local, &Rate)>(),
    ))?;
    let barrier = &Barrier::new(3);
    thread::scope(|s| {
        s.spawn(move || {
            barrier.wait();
            left.each(|_, a, r| a.0 += r.0);
            left.batches(|_, a, r| {
                for (a, r) in a.iter_mut().zip(r) {
                    a.0 += r.0;
                }
            });
        });
        s.spawn(move || {
            barrier.wait();
            right.each(|_, b, r| b.0 -= r.0);
        });
        barrier.wait();
        local.each(|_, t, r| t.0.set(t.0.get() + r.0));
    });
    assert_eq!(cell.get(), 266);
    for (i, id) in ids.into_iter().enumerate() {
        assert_eq!(w.read::<A>(id).unwrap().0, i as i32 + 4);
        assert_eq!(w.read::<B>(id).unwrap().0, 3 * i as i32 - 2);
    }
    Ok(())
}

#[test]
fn shared_and_partially_matching_tables() {
    let mut w = World::new();
    let x = w.spawn((A(1),));
    let y = w.spawn((A(2), Rate(2)));
    let z = w.spawn((Rate(3),));
    let (mut a, mut b, mut c, mut d) = w
        .split_queries((
            select::<(&A, &A, &Rate)>(),
            select::<(&A,)>(),
            select::<(&Rate,)>(),
            select::<(&Tag,)>(),
        ))
        .unwrap();
    let mut one = vec![];
    a.each(|id, p, q, r| {
        assert!(std::ptr::eq(p, q));
        one.push((id, p.0 + r.0));
    });
    assert_eq!(one, [(y, 4)]);
    let mut two = vec![];
    b.each(|id, _| two.push(id));
    let mut three = vec![];
    c.each(|id, _| three.push(id));
    assert_eq!(two, [x, y]);
    assert_eq!(three, [y, z]);
    d.each(|_, _| panic!("empty selection ran"));
}

#[test]
fn send_only_exclusive_column_is_transferable() {
    let mut w = World::new();
    let id = w.spawn((SendOnly(Cell::new(7)),));
    let (mut a, _) = w
        .split_queries((select::<(&mut SendOnly,)>(), select::<(&A,)>()))
        .unwrap();
    thread::scope(|s| {
        s.spawn(move || a.each(|_, x| x.0.set(x.0.get() + 1)));
    });
    assert_eq!(w.read::<SendOnly>(id).unwrap().0.get(), 8);
}

#[test]
fn typed_soa_sparse_joins_masks_and_packed_order_after_moves() {
    let mut w = World::new();
    let ids: Vec<_> = (0..257)
        .map(|i| w.spawn((Point([i, 0, 0]), A(i), Rate(3))))
        .collect();
    for (i, &id) in ids.iter().enumerate().rev() {
        if i % 2 == 1 {
            w.insert(id, Extra(2)).unwrap();
        }
        if i % 5 == 0 {
            w.insert(id, Skip).unwrap();
        }
        if i % 7 == 0 {
            w.insert(id, Group(A(i as i32), B(1))).unwrap();
        }
    }
    for &id in ids.iter().step_by(4) {
        w.insert(id, Tag).unwrap();
    }
    for &id in ids.iter().step_by(12) {
        w.remove::<Tag>(id).unwrap();
    }
    let (mut coords, mut mixed, mut packed, mut sparse) = w
        .split_queries((
            select::<(&mut Point, &Rate)>().without::<Tag>(),
            select::<(&mut A, &Extra, &Rate)>().without::<Skip>(),
            select::<(&mut Pair,)>(),
            select::<(&Rate,)>().with::<Extra>().without::<Skip>(),
        ))
        .unwrap();
    let selected = thread::scope(|s| {
        s.spawn(move || {
            coords.batches(|ids, [x, y, z], r| {
                assert_eq!(ids.len(), r.len());
                for i in 0..x.len() {
                    y[i] = x[i] + r[i].0;
                    z[i] = 1;
                }
            })
        });
        s.spawn(move || mixed.each(|_, a, e, r| a.0 += e.0 * r.0));
        let all = &ids;
        s.spawn(move || {
            packed.packed(|table, rows, (a, b)| {
                for ((row, a), b) in rows.iter().zip(a).zip(b) {
                    assert_eq!(table[*row], all[a.0 as usize]);
                    b.0 += a.0;
                }
            })
        });
        let mut used = 0;
        sparse.each(|_, _| used += 1);
        used
    });
    assert_eq!(
        selected,
        (0..257).filter(|i| i % 2 == 1 && i % 5 != 0).count()
    );
    for (i, id) in (0..257).zip(ids) {
        let tagged = i % 4 == 0 && i % 12 != 0;
        assert_eq!(
            w.read::<Point>(id).unwrap().0,
            if tagged { [i, 0, 0] } else { [i, i + 3, 1] }
        );
        assert_eq!(
            w.read::<A>(id).unwrap().0,
            i + if i % 2 == 1 && i % 5 != 0 { 6 } else { 0 }
        );
        if i % 7 == 0 {
            assert_eq!(w.read::<Pair>(id).unwrap().1.0, i + 1);
        }
    }
}

#[test]
fn unwind_releases_the_views_without_poisoning_the_world() {
    let mut w = World::new();
    let id = w.spawn((A(7), B(8)));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (mut a, mut b) = w
            .split_queries((select::<(&mut A,)>(), select::<(&mut B,)>()))
            .unwrap();
        thread::scope(|s| {
            s.spawn(move || {
                a.each(|_, a| {
                    a.0 = 5;
                    panic!("injected failure")
                })
            });
            b.each(|_, b| b.0 += 1);
        });
    }));
    assert!(result.is_err());
    assert_eq!(w.remove::<A>(id).unwrap().0, 5);
    assert_eq!(w.remove::<B>(id).unwrap().0, 9);
    w.despawn(id).unwrap();
}

#[test]
fn generic_conflicts_are_rejected_before_borrowing_any_table() {
    fn borrow<T: Component, U: Component>(w: &mut World) -> Result<(), QueryConflict> {
        let _ = w.split_queries((select::<(&mut T,)>(), select::<(&U,)>()))?;
        Ok(())
    }
    fn writers<T: Component, U: Component>(w: &mut World) -> Result<(), QueryConflict> {
        let _ = w.split_queries((
            select::<(&mut T,)>().with::<Tag>(),
            select::<(&mut U,)>().without::<Tag>(),
        ))?;
        Ok(())
    }
    fn within<T: Component, U: Component>(w: &mut World) -> Result<(), QueryConflict> {
        let _ = w.split_queries((select::<(&Rate,)>(), select::<(&T, &mut U)>()))?;
        Ok(())
    }
    let mut w = World::new();
    for _ in 0..2 {
        borrow::<A, B>(&mut w).unwrap();
        writers::<A, B>(&mut w).unwrap();
        within::<A, B>(&mut w).unwrap();
        let err = borrow::<A, A>(&mut w).unwrap_err();
        assert_eq!(
            err,
            QueryConflict {
                component: std::any::type_name::<A>(),
                first: (1, Write),
                second: (2, Read),
            }
        );
        assert!(err.to_string().contains("query 1 Write, query 2 Read"));
        let err = writers::<A, A>(&mut w).unwrap_err();
        assert_eq!((err.first, err.second), ((1, Write), (2, Write)));
        let err = within::<A, A>(&mut w).unwrap_err();
        assert_eq!((err.first, err.second), ((2, Read), (2, Write)));
        w.spawn((A(1), B(2), Rate(3)));
    }
}

#[test]
fn one_worker_can_take_two_explicit_views() -> Result<(), QueryConflict> {
    use ecs::QueryView;

    fn process(
        mut left: QueryView<'_, (&mut A, &Rate)>,
        mut right: QueryView<'_, (&mut B, &Rate)>,
    ) {
        left.each(|_, a, rate| a.0 += rate.0);
        right.each(|_, b, rate| b.0 -= rate.0);
    }

    let mut w = World::new();
    let x = w.spawn((A(1), Rate(2)));
    let y = w.spawn((A(3), B(4), Rate(5)));
    let (left, right, mut rates) = w.split_queries((
        select::<(&mut A, &Rate)>(),
        select::<(&mut B, &Rate)>(),
        select::<(&Rate,)>(),
    ))?;
    let mut total = 0;
    thread::scope(|s| {
        s.spawn(move || process(left, right));
        rates.each(|_, r| total += r.0);
    });
    assert_eq!(total, 7);
    assert_eq!(w.read::<A>(x).unwrap().0, 3);
    assert_eq!(w.read::<A>(y).unwrap().0, 8);
    assert_eq!(w.read::<B>(y).unwrap().0, -1);
    Ok(())
}

#[test]
fn named_system_accepts_a_filtered_view_and_checks_sparse_membership() {
    use ecs::{QueryView, With, Without};
    fn process(mut q: QueryView<'_, (&mut A,), Without<Skip, With<Tag>>>) {
        q.each(|_, a| a.0 += 1);
    }
    let mut w = World::new();
    let x = w.spawn((A(1), Tag));
    let y = w.spawn((A(2), Tag, Skip));
    let z = w.spawn((A(3),));
    let (a, mut other) = w
        .split_queries((
            select::<(&mut A,)>().with::<Tag>().without::<Skip>(),
            select::<(&mut Skip,)>(),
        ))
        .unwrap();
    thread::scope(|s| {
        s.spawn(move || process(a));
        other.each(|id, _| assert_eq!(id, y));
    });
    assert_eq!(w.read::<A>(x).unwrap().0, 2);
    assert_eq!(w.read::<A>(y).unwrap().0, 2);
    assert_eq!(w.read::<A>(z).unwrap().0, 3);
}
