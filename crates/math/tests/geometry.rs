use cornerstone_math::{DVec3, Mat3, Mat4, Matrix, Quat, Vec3, Vec4, Vector, approx_eq};
use std::f32::consts::{FRAC_PI_2, PI};

#[test]
fn basis_homogeneous_coordinates_and_component_arithmetic() {
    assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
    assert_eq!(Vec3::Z.cross(Vec3::Y), Vec3::X.scale(-1.));
    assert_eq!(Vec3::Y.direction(), Vec4::Y);
    assert_eq!(Vec3::Z.point(), Vec4::Z.add(Vec4::W));
    assert_eq!(Vec4::X.xyz(), Vec3::X);
    let mut v = Vector([1., 2., 3., 4.]);
    v = v.mul_elements(Vector([2., 4., 6., 8.]));
    v = v.div_elements(Vector([2., 2., 3., 4.]));
    v = v.add(Vector::splat(2.));
    v = v.sub(Vector::ONE);
    assert_eq!(v, Vector([2., 5., 7., 9.]));
    assert_eq!(v.divide(2.), Vector([1., 2.5, 3.5, 4.5]));
}

#[test]
fn tolerance_and_normalization_extremes() {
    assert!(approx_eq(0., -1e-7, 1e-6));
    assert!(approx_eq(1e8, 1e8 + 1., 1e-6));
    assert!(!approx_eq(0., 0.1, 1e-6));
    assert!(!approx_eq(f32::NAN, f32::NAN, 1e-6));
    assert!(approx_eq(f64::INFINITY, f64::INFINITY, 0.));
    assert!(!approx_eq(f64::INFINITY, 0., 1e-6));
    assert!(!approx_eq(1., 1., -1.));
    for v in [
        Vec3::ZERO,
        Vector([0., 1., f32::NAN]),
        Vector([f32::INFINITY, 0., 0.]),
    ] {
        assert!(v.try_normalize().is_none());
    }
    assert_eq!((DVec3::X.scale(f64::MAX)).try_normalize(), Some(DVec3::X));
    assert_eq!(
        (DVec3::Y.scale(f64::MIN_POSITIVE)).try_normalize(),
        Some(DVec3::Y)
    );
}

#[test]
fn right_handed_axis_angle_and_quaternion() {
    let turn = Mat3::rotation_axis_angle(Vec3::Y, FRAC_PI_2).unwrap();
    let expected = Matrix::from_rows([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]);
    assert!(turn.approx_eq_rows(&expected, 1e-6));
    assert!((turn.transpose().matmul(turn)).approx_eq_rows(&Mat3::IDENTITY, 1e-6));
    assert!(Mat3::rotation_axis_angle(Vec3::ZERO, 1.).is_none());
    assert!(Quat::from_axis_angle(Vec3::X, f32::NAN).is_none());
    assert!(Quat::from_xyzw(Vec4::ZERO).is_none());
    let half_turn = Quat::from_xyzw(Vec4::Y.scale(3.)).unwrap();
    assert_eq!(
        half_turn.to_matrix().mul_vector(Vec3::Z),
        Vec3::Z.scale(-1.)
    );
    let double = Matrix::rotation_axis_angle(DVec3::X, std::f64::consts::FRAC_PI_2).unwrap();
    assert!((double.mul_vector(DVec3::Y)).approx_eq(DVec3::Z, 1e-14));
}

#[test]
fn hierarchy_uses_parent_times_local_and_preserves_directions() {
    let rotation = Quat::from_axis_angle(Vec3::Z, FRAC_PI_2).unwrap();
    let parent = Mat4::from_trs(Vector([10., 20., 30.]), rotation, Vector([2., 3., 4.]));
    let child = Mat4::translation(Vector([2., 1., -1.]));
    let world = parent.matmul(child);
    assert!(
        world
            .transform_point(Vec3::ZERO)
            .approx_eq(Vector([7., 24., 26.]), 1e-6)
    );
    assert!(
        world
            .transform_direction(Vec3::Y)
            .approx_eq(Vector([-3., 0., 0.]), 1e-6)
    );
    assert!(
        world
            .transform_point(Vec3::X)
            .approx_eq(parent.transform_point(child.transform_point(Vec3::X)), 1e-6)
    );
    assert_eq!(
        Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
        Mat4::IDENTITY
    );
}

#[test]
fn look_at_maps_eye_to_origin_and_target_to_negative_z() {
    let eye = Vector([3., 0., 0.]);
    let view = Mat4::look_at(eye, Vec3::ZERO, Vec3::Y).unwrap();
    assert_eq!(view.transform_point(eye), Vec3::ZERO);
    assert_eq!(view.transform_point(Vec3::ZERO), Vector([0., 0., -3.]));
    assert_eq!(view.transform_direction(Vec3::Y), Vec3::Y);
    assert!(Mat4::look_at(eye, eye, Vec3::Y).is_none());
    assert!(Mat4::look_at(eye, Vec3::ZERO, Vec3::X).is_none());
}

#[test]
fn vulkan_depth_and_y_flip() {
    let project = |matrix: Mat4, point: Vec3| {
        let clip = matrix.mul_vector(point.point());
        clip.xyz().divide(clip[3])
    };
    let finite = Mat4::perspective_reverse_z(FRAC_PI_2, 2., 0.5, Some(100.)).unwrap();
    let infinite = Mat4::perspective_reverse_z(FRAC_PI_2, 2., 0.5, None).unwrap();
    for projection in [finite, infinite] {
        let near = project(projection, Vector([1., 0.5, -0.5]));
        assert!(near.approx_eq(Vector([1., -1., 1.]), 1e-6));
        let origin = project(projection, Vec3::Z.scale(-1.));
        let x = project(projection, Vec3::X.sub(Vec3::Z)).sub(origin);
        let y = project(projection, Vec3::Y.sub(Vec3::Z)).sub(origin);
        assert!(x.cross(y)[2] < 0.);
        assert!(origin[2] > 0. && origin[2] < near[2]);
    }
    assert!(approx_eq(
        project(finite, Vec3::Z.scale(-100.))[2],
        0.,
        1e-6
    ));
    assert!(approx_eq(
        project(infinite, Vec3::Z.scale(-100.))[2],
        0.005,
        1e-6
    ));
}

#[test]
fn invalid_frusta_are_rejected() {
    for invalid in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(Mat4::perspective_reverse_z(invalid, 1., 1., None).is_none());
        assert!(Mat4::perspective_reverse_z(1., invalid, 1., None).is_none());
        assert!(Mat4::perspective_reverse_z(1., 1., invalid, None).is_none());
        assert!(Mat4::perspective_reverse_z(1., 1., 1., Some(invalid)).is_none());
    }
    assert!(Mat4::perspective_reverse_z(PI, 1., 1., None).is_none());
    assert!(Mat4::perspective_reverse_z(1., 1., 1., Some(1.)).is_none());
}
