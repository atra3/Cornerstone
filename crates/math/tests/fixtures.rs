//! JARPG's typed vector and matrix tables, including the narrow integer cases.
use cornerstone_math::{Matrix, Vector};
use std::num::Wrapping;

struct VectorFixture<T> {
    lhs: [T; 5],
    rhs: [T; 5],
    scalar: T,
    sums: [T; 5],
    differences: [T; 5],
    scaled: [T; 5],
    squared_lengths: [T; 5],
}

impl<T> VectorFixture<T>
where
    T: cornerstone_math::Scalar + cornerstone_math::Arithmetic + std::fmt::Debug + PartialEq,
{
    fn check<const N: usize>(&self) {
        let prefix = |values: [T; 5]| Vector::<T, N>(std::array::from_fn(|i| values[i]));
        let a = prefix(self.lhs);
        let b = prefix(self.rhs);
        assert_eq!(a.length_squared(), self.squared_lengths[N - 1]);
        assert_eq!(a.add(b), prefix(self.sums));
        assert_eq!(a.sub(b), prefix(self.differences));
        assert_eq!(a.scale(self.scalar), prefix(self.scaled));
    }

    fn check_all_widths(&self) {
        self.check::<1>();
        self.check::<2>();
        self.check::<3>();
        self.check::<4>();
        self.check::<5>();
    }
}

macro_rules! integer_cases {
    ($($ty:ident),+) => {$(
        #[test]
        fn $ty() {
            let convert = |x: i32| Wrapping(x as $ty);
            VectorFixture {
                lhs: [3, 111, 0, 90, 200].map(convert),
                rhs: [250, 0, 50, 1, 20].map(convert),
                scalar: convert(3),
                sums: [253, 111, 50, 91, 220].map(convert),
                differences: [-247, 111, -50, 89, 180].map(convert),
                scaled: [9, 333, 0, 270, 600].map(convert),
                squared_lengths: [9, 12330, 12330, 20430, 60430].map(convert),
            }.check_all_widths();
            let plain = Vector::<$ty, 3>([2, 4, 6]);
            assert_eq!(plain.length_squared(), 56);
            assert_eq!(plain.add(plain).divide(2), plain);
        }
    )+};
}
integer_cases!(u8, u16, u32, u64, i8, i16, i32, i64);

macro_rules! float_case {
    ($ty:ident) => {
        #[test]
        fn $ty() {
            VectorFixture::<$ty> {
                lhs: [-3., 111., 0., 90.5, 200.],
                rhs: [250., 0., -50., 1., 20.],
                scalar: 3.5,
                sums: [247., 111., -50., 91.5, 220.],
                differences: [-253., 111., 50., 89.5, 180.],
                scaled: [-10.5, 388.5, 0., 316.75, 700.],
                squared_lengths: [9., 12330., 12330., 20520.25, 60520.25],
            }
            .check_all_widths();
        }
    };
}
float_case!(f32);
float_case!(f64);

fn matrix_fixture<const R: usize, const C: usize, const K: usize>(
    a: Matrix<u32, R, C>,
    b: Matrix<u32, C, K>,
    v: Vector<u32, C>,
    product: Matrix<u32, R, K>,
    transformed: Vector<u32, R>,
) {
    macro_rules! check {
        ($ty:ty) => {{
            let convert = |x| x as $ty;
            let matrix = a.map_elements(convert);
            assert_eq!(
                matrix.matmul(b.map_elements(convert)),
                product.map_elements(convert)
            );
            assert_eq!(matrix.mul_vector(v.map(convert)), transformed.map(convert));
            assert_eq!(matrix.transpose().transpose(), matrix);
            assert_eq!(matrix.matmul(Matrix::IDENTITY), matrix);
            assert_eq!(Matrix::IDENTITY.matmul(matrix), matrix);
        }};
    }
    check!(u32);
    check!(f32);
    check!(f64);
}

#[test]
fn two_by_two() {
    matrix_fixture(
        Matrix::from_rows([[1, 2], [3, 4]]),
        Matrix::from_rows([[5, 6], [7, 8]]),
        Vector([3, 4]),
        Matrix::from_rows([[19, 22], [43, 50]]),
        Vector([11, 25]),
    );
}

#[test]
fn three_by_three() {
    matrix_fixture(
        Matrix::from_rows([[5, 6, 7], [8, 9, 10], [11, 12, 13]]),
        Matrix::from_rows([[14, 15, 16], [17, 18, 19], [20, 21, 22]]),
        Vector([3, 4, 9]),
        Matrix::from_rows([[312, 330, 348], [465, 492, 519], [618, 654, 690]]),
        Vector([102, 150, 198]),
    );
}

#[test]
fn four_by_three_times_three_by_five() {
    matrix_fixture(
        Matrix::from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]),
        Matrix::from_rows([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]),
        Vector([3, 4, 9]),
        Matrix::from_rows([
            [46, 52, 58, 64, 70],
            [100, 115, 130, 145, 160],
            [154, 178, 202, 226, 250],
            [208, 241, 274, 307, 340],
        ]),
        Vector([38, 86, 134, 182]),
    );
}

#[test]
fn four_by_four() {
    matrix_fixture(
        Matrix::from_rows([
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ]),
        Matrix::from_rows([
            [17, 18, 19, 20],
            [21, 22, 23, 24],
            [25, 26, 27, 28],
            [29, 30, 31, 32],
        ]),
        Vector([17, 18, 19, 20]),
        Matrix::from_rows([
            [250, 260, 270, 280],
            [618, 644, 670, 696],
            [986, 1028, 1070, 1112],
            [1354, 1412, 1470, 1528],
        ]),
        Vector([190, 486, 782, 1078]),
    );
}

#[test]
fn rows_columns_conversions_and_const_transpose() {
    const A: Matrix<i32, 4, 3> =
        Matrix::from_rows([[1, 2, 3], [5, 6, 7], [9, 10, 11], [13, 14, 15]]);
    const AT: Matrix<i32, 3, 4> = A.transpose();
    const {
        assert!(AT.0[2].0[3] == 15 && AT.0[0].0[2] == 9);
    }
    assert_eq!(
        AT,
        Matrix::from_rows([[1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]])
    );
    assert_eq!(A.column(1), AT.row(1));
    assert_eq!(Matrix::from(A.0.map(|row| row.0)), A);
    assert_eq!(A.map_elements(f64::from).map_elements(|x| x as i32), A);
    assert_eq!(
        Vector([1., 2., 3., 4.]).map(|x| x as i32),
        Vector([1, 2, 3, 4])
    );
    let square = Matrix::from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
    assert_eq!(
        square.transpose(),
        Matrix::from_rows([[1, 4, 7], [2, 5, 8], [3, 6, 9]])
    );
    assert_eq!(square.trace(), 15);
    assert_eq!(
        square.extend_identity::<4>().column(3),
        Vector([0, 0, 0, 1])
    );
}

#[test]
fn batch_of_ten_vectors() {
    let points = std::array::from_fn::<_, 10, _>(|i| {
        Vector([101., 201., 301.]).add(Vector::splat(i as f32))
    });
    let mut batch = Vector::pack(points);
    let other = Vector::pack(points.map(|p| p.add(Vector::splat(300.))));
    batch = batch.add(other);
    assert_eq!(
        batch.unpack(),
        std::array::from_fn(|i| Vector([502., 702., 902.]).add(Vector::splat(2. * i as f32)))
    );
    batch = batch.sub(other);
    let factors = Vector([2., 4., 8.]);
    batch = batch.scale_rows(factors);
    assert_eq!(batch.unpack(), points.map(|p| p.mul_elements(factors)));
    batch = batch.divide_rows(factors);
    assert_eq!(batch.unpack(), points);
    assert_eq!(
        batch.dot(other),
        Vector(points.map(|p| p.dot(p.add(Vector::splat(300.)))))
    );
}
