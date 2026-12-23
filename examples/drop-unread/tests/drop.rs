use drop_unread::DropUnread;
use moonlet::{System, Topology};
use moonlet_compile::{Context, Ir, Pipeline};
use moonlet_logical::{flatten, File, Options};

fn compile(model: &str, passes: &Pipeline) -> System {
    let model = flatten(&File::parse(model).unwrap(), Options::default()).unwrap().0;
    let topology = Topology::parse("g", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let cx = Context::new("place f on G:\n  chip: h\n".parse().unwrap(), topology);
    let Ir::System(s) = passes.run(&cx, model, None).unwrap().ir else { panic!("the last pass makes a system") };
    s
}

#[test]
fn unread_values_are_gone() {
    // b is not read, and so neither are the reduction, a and v
    let with = "f(x : {t:8, h:4}, w : {h, o:16}, v : {h, o}):\n  a = x *[h] v\n  b = silu(a)\n  y = x *[h] w\n  return y\n";
    let without = "f(x : {t:8, h:4}, w : {h, o:16}):\n  y = x *[h] w\n  return y\n";
    let standard = Pipeline::standard();
    let mut dropping = Pipeline::standard();
    dropping.insert_after("lower", DropUnread).unwrap();

    let names = |s: &System| s.program.instrs.iter().map(|p| p.instr.out.name.to_string()).collect::<Vec<_>>();
    assert_eq!(names(&compile(with, &standard)), ["x", "w", "v", "a.p", "a", "b", "f.p", "f"]);
    assert_eq!(names(&compile(with, &dropping)), ["x", "w", "f.p", "f"]);
    // nothing to do
    assert_eq!(compile(without, &dropping), compile(without, &standard));
}

#[test]
fn it_only_fits_after_lower() {
    let mut p = Pipeline::standard();
    assert_eq!(p.insert_after("divide", DropUnread).unwrap_err().to_string(), "the pass drop-unread reads the system IR, but divide before it makes the divided IR");
}
