//! The devices of all programs of a system together.

use crate::{Error, Machine};
use moonlet::{Coord, Name, Section, System, SystemFile};

/// The devices of one named program. **Provisional**, as named programs are (`SPEC.md` 1.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Crew {
    pub name: Name,
    /// The kind of device, `chip`.
    pub kind: Name,
    /// The number of each device in the run, in the order of the numbers within the program.
    pub devices: Vec<usize>,
    /// The levels of the program, counted within it.
    pub machine: Machine,
}

/// A system with the devices that it runs on.
pub(crate) struct Layout {
    pub(crate) system: SystemFile,
    /// One per program of the system.
    pub(crate) machines: Vec<Machine>,
    /// The same with names. Empty for a system with one unnamed program.
    pub(crate) crews: Vec<Crew>,
    /// The coordinates in the topology, per device of the run.
    pub(crate) coords: Vec<Vec<Coord>>,
    /// The program and the number within it, per device of the run.
    pub(crate) home: Vec<(usize, usize)>,
}

impl Layout {
    /// The run numbers the devices that some program uses: first the first kind, then the others, each in the order of the topology.
    pub(crate) fn of(system: SystemFile) -> Result<Layout, Error> {
        if let [Section { head: None, program, returns }] = &system.sections[..] {
            let machine = Machine::of(&System { topology: system.topology.clone(), ops: vec![], program: program.clone(), returns: returns.clone() })?;
            let all = 0..machine.devices();
            let (coords, home) = all.map(|d| (machine.coords(d), (0, d))).unzip();
            return Ok(Layout { crews: vec![], coords, home, machines: vec![machine], system });
        }
        let graph = system.topology.graph()?;
        let (mut crews, mut used) = (vec![], vec![]);
        for (k, s) in system.sections.iter().enumerate() {
            let head = s.head.as_ref().expect("a program without a name is alone in its file, and returns a value");
            let d = head.on.devices(&system.topology)?;
            for (local, (e, coords)) in d.elements.iter().zip(d.coords).enumerate() {
                let at = graph.elements.iter().position(|(x, _)| x == e).expect("devices are elements of the graph");
                used.push((at, (k, local), coords));
            }
            let machine = Machine::new(d.levels.levels.into_iter().map(|l| (l.name, l.count)).collect(), vec![])?;
            crews.push(Crew { name: head.name.clone(), kind: head.on.kind.clone(), devices: vec![0; d.elements.len()], machine });
        }
        used.sort_by_key(|u| u.0);
        for (device, (_, (k, local), _)) in used.iter().enumerate() {
            crews[*k].devices[*local] = device;
        }
        let machines = crews.iter().map(|c| c.machine.clone()).collect();
        let (home, coords) = used.into_iter().map(|(_, home, coords)| (home, coords)).unzip();
        Ok(Layout { system, machines, crews, coords, home })
    }

    pub(crate) fn devices(&self) -> usize {
        self.home.len()
    }

    /// The name of the program of a device.
    pub(crate) fn name(&self, device: usize) -> Option<&Name> {
        self.crews.get(self.home[device].0).map(|c| &c.name)
    }

    /// The kind of a device, if the programs have names.
    pub(crate) fn kind(&self, device: usize) -> Option<&Name> {
        self.crews.get(self.home[device].0).map(|c| &c.kind)
    }
}
