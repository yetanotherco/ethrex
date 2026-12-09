//! State reads around SSTORE, CALL and SELFDESTRUCT gas and static checks, using a pre-state
//! that records every read that reaches it. Both forks check known CALL gas costs before
//! reading the target. In a static frame, where a value CALL, an SSTORE and a SELFDESTRUCT halt
//! whatever they would read, BPO2 reads nothing: the value CALL once its known costs fit, the
//! SSTORE once the stipend sentry has passed, the SELFDESTRUCT once its known costs fit. Outside
//! a static frame, BPO2 reads the SSTORE slot before charging once the sentry has passed, and the
//! SELFDESTRUCT beneficiary before charging.

use std::cell::RefCell;
use std::collections::BTreeMap;

use crypto::{Crypto, HostCrypto, KECCAK_EMPTY};
use evm::code::Code;
use evm::execution::{BlockEnv, TxEnv, TxHost};
use evm::fork::{Amsterdam, Bpo2, Fork};
use evm::gas::GasMeter;
use evm::interpreter::{Exception, Frame, Halt, Message, Pool};
use evm::logs::Logs;
use evm::state::{Account, Fatal, State, StateError, StateSource};
use evm::transaction::CheckedList;
use primitives::{Address, B256, U256};

/// A read that reached the pre-state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    Account(Address),
    Storage(Address, B256),
    Code(B256),
}

#[derive(Default)]
struct World {
    accounts: BTreeMap<Address, Account>,
    unavailable_account: Option<Address>,
    unavailable_slot: Option<(Address, B256)>,
    codes: BTreeMap<B256, Vec<u8>>,
}

impl World {
    fn with(mut self, address: Address, balance: u64, code: &[u8]) -> Self {
        let code_hash = HostCrypto.keccak256(code);
        self.codes.insert(code_hash, code.to_vec());
        self.accounts.insert(
            address,
            Account {
                nonce: U256::ONE,
                balance: U256::from_u64(balance),
                code_hash,
            },
        );
        self
    }
}

/// The world as a pre-state that logs each read reaching it.
struct Recording<'w> {
    world: &'w World,
    reads: RefCell<Vec<Read>>,
}

impl<'w> StateSource<'w> for Recording<'w> {
    fn account<C: Crypto>(
        &mut self,
        address: &Address,
        _: &C,
    ) -> Result<Option<Account>, StateError> {
        self.reads.borrow_mut().push(Read::Account(*address));
        if self.world.unavailable_account == Some(*address) {
            return Err(StateError::Placeholder);
        }
        Ok(self.world.accounts.get(address).copied())
    }

    fn storage<C: Crypto>(
        &mut self,
        address: &Address,
        key: &B256,
        _: &C,
    ) -> Result<U256, StateError> {
        self.reads.borrow_mut().push(Read::Storage(*address, *key));
        if self.world.unavailable_slot == Some((*address, *key)) {
            return Err(StateError::Placeholder);
        }
        Ok(U256::ONE)
    }

    fn code(&mut self, code_hash: &B256) -> Result<&'w [u8], StateError> {
        self.reads.borrow_mut().push(Read::Code(*code_hash));
        self.world
            .codes
            .get(code_hash)
            .map(Vec::as_slice)
            .ok_or(StateError::MissingCode)
    }
}

const CONTRACT: Address = Address([0xc0; 20]);
const TARGET: Address = Address([0x7a; 20]);
const DELEGATED: Address = Address([0xd1; 20]);
const DELEGATE: Address = Address([0xde; 20]);
const BENEFICIARY: Address = Address([0xbe; 20]);

const STATIC: Halt = Halt::Exception(Exception::WriteInStaticContext);
const OUT_OF_GAS: Halt = Halt::Exception(Exception::OutOfGas);

fn world() -> World {
    let mut indicator = vec![0xef, 0x01, 0x00];
    indicator.extend_from_slice(&DELEGATE.0);
    World::default()
        .with(CONTRACT, 1_000, &[])
        .with(TARGET, 0, &[0x00])
        .with(DELEGATED, 0, &indicator)
        .with(DELEGATE, 0, &[0x5b, 0x00])
}

fn code_hash(world: &World, address: &Address) -> B256 {
    world.accounts[address].code_hash
}

/// `code` run at `CONTRACT` under `F` with `gas`, in a static frame or not, after the frame's
/// own account was read (a running frame's always was): how it halted and the reads that
/// reached the pre-state while it ran.
fn run<F: Fork>(world: &World, code: &[u8], gas: u64, is_static: bool) -> (Halt, Vec<Read>) {
    run_with_warm_accounts::<F>(world, code, gas, is_static, &[])
}

fn run_with_warm_accounts<F: Fork>(
    world: &World,
    code: &[u8],
    gas: u64,
    is_static: bool,
    warm: &[Address],
) -> (Halt, Vec<Read>) {
    let source = Recording {
        world,
        reads: RefCell::new(Vec::new()),
    };
    let mut state = State::new(source, 16, 16);
    state.begin_transaction();
    for address in warm {
        state.warm_account(address);
    }
    state.account(&CONTRACT, &HostCrypto).unwrap();
    state.source().reads.borrow_mut().clear();
    let block = BlockEnv {
        chain_id: U256::ONE,
        coinbase: Address::ZERO,
        number: 1,
        timestamp: 1,
        prev_randao: B256::ZERO,
        gas_limit: 30_000_000,
        base_fee_per_gas: U256::ONE,
        excess_blob_gas: 0,
        blob_base_fee: Some(U256::ONE),
        slot_number: 0,
        block_hashes: &[],
    };
    let tx = TxEnv {
        origin: Address::ZERO,
        gas_price: U256::ONE,
        blob_hashes: CheckedList::EMPTY,
        precompiles_warm: true,
    };
    let code = Code::new(code);
    let mut pool = Pool::default();
    let message = Message {
        caller: Address::ZERO,
        target: CONTRACT,
        value: U256::ZERO,
        data: &[],
        is_static,
    };
    let mut frame = Frame::for_message(&code, GasMeter::new(gas, 0), message, pool.take());
    let mut logs = Logs::new();
    let halt = frame.run_with::<F, _>(&mut TxHost {
        state: &mut state,
        crypto: &HostCrypto,
        block: &block,
        tx: &tx,
        logs: &mut logs,
        precompile_output: None,
    });
    let reads = state.source().reads.borrow().clone();
    (halt, reads)
}

fn push20(code: &mut Vec<u8>, address: &Address) {
    code.push(0x73);
    code.extend_from_slice(&address.0);
}

/// `PUSH1 2 PUSH1 0 SSTORE`: 6 gas before the SSTORE, which moves slot 0 (1 in the pre-state)
/// away from its original value.
const SSTORE: [u8; 5] = [0x60, 0x02, 0x60, 0x00, 0x55];

/// A call of opcode `op` to `to`, forwarding all gas, with `value` for CALL and CALLCODE and
/// an output range of `out_size` bytes: 7 pushes (21 gas) before the call, 6 for DELEGATECALL
/// and STATICCALL.
fn call(op: u8, to: &Address, value: u8, out_size: u32) -> Vec<u8> {
    let mut code = vec![0x63];
    code.extend_from_slice(&out_size.to_be_bytes());
    code.extend_from_slice(&[0x60, 0x00, 0x60, 0x00, 0x60, 0x00]);
    if matches!(op, 0xf1 | 0xf2) {
        code.extend_from_slice(&[0x60, value]);
    }
    push20(&mut code, to);
    code.extend_from_slice(&[0x61, 0xff, 0xff, op]);
    code
}

/// The gas the pushes of [`call`] take.
fn pushes(op: u8) -> u64 {
    if matches!(op, 0xf1 | 0xf2) { 21 } else { 18 }
}

/// `PUSH20 beneficiary SELFDESTRUCT`: 3 gas before the SELFDESTRUCT.
fn selfdestruct(beneficiary: &Address) -> Vec<u8> {
    let mut code = Vec::new();
    push20(&mut code, beneficiary);
    code.push(0xff);
    code
}

fn slot_zero() -> Read {
    Read::Storage(CONTRACT, B256::ZERO)
}

#[test]
fn read_order_bpo2_sstore_in_a_static_frame_reads_nothing() {
    // Past the sentry the static check fails before the slot is read; within the sentry the
    // frame is out of gas first, as in the spec.
    let world = world();
    for gas in [6 + 2_301, 100_000] {
        let (halt, reads) = run::<Bpo2>(&world, &SSTORE, gas, true);
        assert_eq!((halt, reads), (STATIC, vec![]), "{gas}");
    }
    let (halt, reads) = run::<Bpo2>(&world, &SSTORE, 6 + 2_300, true);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
}

#[test]
fn read_order_bpo2_sstore_above_the_stipend_that_cannot_pay_reads_the_slot() {
    // 2,400 gas passes the sentry (more than 2,300) but not a cold write's 2,100 + 2,900.
    let world = world();
    let (halt, reads) = run::<Bpo2>(&world, &SSTORE, 6 + 2_400, false);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![slot_zero()]));
}

#[test]
fn read_order_bpo2_sstore_within_the_stipend_reads_nothing() {
    let world = world();
    let (halt, reads) = run::<Bpo2>(&world, &SSTORE, 6 + 2_300, false);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
}

#[test]
fn read_order_amsterdam_sstore_within_the_stipend_reads_nothing() {
    let world = world();
    let (halt, reads) = run::<Amsterdam>(&world, &SSTORE, 6 + 2_300, false);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
}

#[test]
fn read_order_amsterdam_sstore_in_a_static_frame_reads_nothing() {
    let world = world();
    let (halt, reads) = run::<Amsterdam>(&world, &SSTORE, 100_000, true);
    assert_eq!((halt, reads), (STATIC, vec![]));
}

#[test]
fn read_order_bpo2_call_with_value_in_a_static_frame_reads_nothing() {
    // The cold access and the transfer fit (2,600 + 9,000), so the static check fails before
    // the target is read; one gas short of them the frame is out of gas first.
    let world = world();
    let code = call(0xf1, &TARGET, 1, 0);
    let known = pushes(0xf1) + 2_600 + 9_000;
    for gas in [known, known + 1, 100_000] {
        let (halt, reads) = run::<Bpo2>(&world, &code, gas, true);
        assert_eq!((halt, reads), (STATIC, vec![]), "{gas}");
    }
    let (halt, reads) = run::<Bpo2>(&world, &code, known - 1, true);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
}

#[test]
fn read_order_amsterdam_call_with_value_in_a_static_frame_reads_nothing() {
    let world = world();
    let code = call(0xf1, &TARGET, 1, 0);
    let (halt, reads) = run::<Amsterdam>(&world, &code, 100_000, true);
    assert_eq!((halt, reads), (STATIC, vec![]));
}

#[test]
fn read_order_bpo2_selfdestruct_in_a_static_frame_reads_nothing() {
    // SELFDESTRUCT's 5,000 and the cold access's 2,600 fit, so the static check fails before
    // the beneficiary is read; one gas short of them the frame is out of gas first.
    let world = world();
    let code = selfdestruct(&BENEFICIARY);
    let known = 3 + 5_000 + 2_600;
    for gas in [known, known + 1, 100_000] {
        let (halt, reads) = run::<Bpo2>(&world, &code, gas, true);
        assert_eq!((halt, reads), (STATIC, vec![]), "{gas}");
    }
    let (halt, reads) = run::<Bpo2>(&world, &code, known - 1, true);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
    // A warm beneficiary costs no access.
    let warm = [BENEFICIARY];
    let known = 3 + 5_000;
    assert_eq!(
        run_with_warm_accounts::<Bpo2>(&world, &code, known, true, &warm),
        (STATIC, vec![])
    );
    assert_eq!(
        run_with_warm_accounts::<Bpo2>(&world, &code, known - 1, true, &warm),
        (OUT_OF_GAS, vec![])
    );
}

#[test]
fn read_order_bpo2_static_frame_writes_halt_on_a_witness_without_their_target() {
    // The witness lacks the value CALL's target, the SSTORE's slot or the SELFDESTRUCT's
    // beneficiary. Outside a static frame each reads it and finds the witness short; in a
    // static frame each halts as the spec does, whatever it holds, and reads nothing.
    let missing = Halt::Abort(Fatal::State(StateError::Placeholder));
    let mut world = world();
    world.unavailable_account = Some(BENEFICIARY);
    world.unavailable_slot = Some((CONTRACT, B256::ZERO));
    let value_call = call(0xf1, &BENEFICIARY, 1, 0);
    let cases: [(&[u8], Read); 3] = [
        (&value_call, Read::Account(BENEFICIARY)),
        (&SSTORE, slot_zero()),
        (&selfdestruct(&BENEFICIARY), Read::Account(BENEFICIARY)),
    ];
    for (code, read) in cases {
        assert_eq!(
            run::<Bpo2>(&world, code, 100_000, false),
            (missing, vec![read]),
            "{code:02x?}"
        );
        assert_eq!(
            run::<Bpo2>(&world, code, 100_000, true),
            (STATIC, vec![]),
            "{code:02x?}"
        );
    }
}

#[test]
fn read_order_amsterdam_selfdestruct_in_a_static_frame_reads_nothing() {
    let world = world();
    let (halt, reads) = run::<Amsterdam>(&world, &selfdestruct(&BENEFICIARY), 100_000, true);
    assert_eq!((halt, reads), (STATIC, vec![]));
}

#[test]
fn read_order_bpo2_selfdestruct_that_cannot_pay_reads_nothing() {
    // Short of SELFDESTRUCT's 5,000 and the cold access's 2,600, the frame is out of gas before
    // the beneficiary is read, as in geth and revm; at that cost it reads it. The witness here
    // lacks the beneficiary, so a read would abort.
    let mut world = world();
    world.unavailable_account = Some(BENEFICIARY);
    let code = selfdestruct(&BENEFICIARY);
    let known = 3 + 5_000 + 2_600;
    for gas in [3, 3 + 4_000, 3 + 5_000, known - 1] {
        let (halt, reads) = run::<Bpo2>(&world, &code, gas, false);
        assert_eq!((halt, reads), (OUT_OF_GAS, vec![]), "{gas}");
    }
    let missing = Halt::Abort(Fatal::State(StateError::Placeholder));
    assert_eq!(
        run::<Bpo2>(&world, &code, known, false),
        (missing, vec![Read::Account(BENEFICIARY)])
    );
    // A warm beneficiary costs no access: 5,000 is enough to read it.
    let warm = [BENEFICIARY];
    assert_eq!(
        run_with_warm_accounts::<Bpo2>(&world, &code, 3 + 5_000 - 1, false, &warm),
        (OUT_OF_GAS, vec![])
    );
    assert_eq!(
        run_with_warm_accounts::<Bpo2>(&world, &code, 3 + 5_000, false, &warm),
        (missing, vec![Read::Account(BENEFICIARY)])
    );
}

#[test]
fn read_order_bpo2_a_frame_in_debt_reads_nothing_at_sstore_a_call_or_selfdestruct() {
    // One gas short of the pushes before the opcode: the spec halts at the last push, so the
    // opcode never runs.
    let world = world();
    let (halt, reads) = run::<Bpo2>(&world, &SSTORE, 6 - 1, false);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
    for op in [0xf1, 0xf2, 0xf4, 0xfa] {
        let code = call(op, &TARGET, 0, 0);
        let (halt, reads) = run::<Bpo2>(&world, &code, pushes(op) - 1, false);
        assert_eq!((halt, reads), (OUT_OF_GAS, vec![]), "{op:#04x}");
    }
    let (halt, reads) = run::<Bpo2>(&world, &selfdestruct(&BENEFICIARY), 3 - 1, false);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
}

#[test]
fn read_order_amsterdam_selfdestruct_failing_check_gas_reads_nothing() {
    let world = world();
    let (halt, reads) = run::<Amsterdam>(&world, &selfdestruct(&BENEFICIARY), 3 + 4_000, false);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
}

#[test]
fn read_order_bpo2_call_family_checks_known_costs_before_reading() {
    let world = world();
    // Two words of output memory cost 6 gas. A static BPO2 CALL with value halts on the static
    // check once these costs fit, without reading the target; CALLCODE can pass value.
    for (op, value, warm, is_static, base, paid_halt) in [
        (0xf1, 1, &[TARGET][..], true, 9_106, STATIC),
        (0xf2, 1, &[][..], true, 11_606, Halt::Child),
        (0xf4, 0, &[TARGET][..], true, 106, Halt::Child),
        (0xfa, 0, &[][..], false, 2_606, Halt::Child),
    ] {
        let code = call(op, &TARGET, value, 64);
        let gas = pushes(op) + base;
        assert_eq!(
            run_with_warm_accounts::<Bpo2>(&world, &code, gas - 1, is_static, warm),
            (OUT_OF_GAS, vec![]),
            "opcode {op:#04x} below cost"
        );
        for gas in [gas, gas + 1] {
            let reads = if paid_halt == STATIC {
                vec![]
            } else {
                vec![
                    Read::Account(TARGET),
                    Read::Code(code_hash(&world, &TARGET)),
                ]
            };
            assert_eq!(
                run_with_warm_accounts::<Bpo2>(&world, &code, gas, is_static, warm),
                (paid_halt, reads),
                "opcode {op:#04x} with {gas} gas"
            );
        }
    }
}

#[test]
fn read_order_bpo2_call_family_on_a_partial_witness_requires_only_affordable_accounts() {
    // Each call opcode to a cold delegated account, with value where it takes one and one
    // word of output memory (3 gas). The witness lacks the target, then the delegate: a frame
    // one gas short of what precedes a read never makes it, one with that gas makes it and
    // finds the witness short (the block is invalid), and with the account present the call
    // goes on to its child.
    let missing = Halt::Abort(Fatal::State(StateError::Placeholder));
    for (op, value) in [(0xf1, 1), (0xf2, 1), (0xf4, 0), (0xfa, 0)] {
        let mut world = world();
        let code = call(op, &DELEGATED, value, 32);
        let transfer = if value == 0 { 0 } else { 9_000 };
        let base = pushes(op) + 2_600 + transfer + 3;
        let target_reads = vec![
            Read::Account(DELEGATED),
            Read::Code(code_hash(&world, &DELEGATED)),
        ];

        world.unavailable_account = Some(DELEGATED);
        assert_eq!(
            run::<Bpo2>(&world, &code, base - 1, false),
            (OUT_OF_GAS, vec![]),
            "opcode {op:#04x}"
        );
        assert_eq!(
            run::<Bpo2>(&world, &code, base, false),
            (missing, vec![Read::Account(DELEGATED)]),
            "opcode {op:#04x}"
        );

        world.unavailable_account = Some(DELEGATE);
        for (warm, delegate_cost) in [(&[][..], 2_600), (&[DELEGATE][..], 100)] {
            let cost = base + delegate_cost;
            assert_eq!(
                run_with_warm_accounts::<Bpo2>(&world, &code, cost - 1, false, warm),
                (OUT_OF_GAS, target_reads.clone()),
                "opcode {op:#04x}, delegate access {delegate_cost}"
            );
            let mut reads = target_reads.clone();
            reads.push(Read::Account(DELEGATE));
            assert_eq!(
                run_with_warm_accounts::<Bpo2>(&world, &code, cost, false, warm),
                (missing, reads.clone()),
                "opcode {op:#04x}, delegate access {delegate_cost}"
            );

            world.unavailable_account = None;
            reads.push(Read::Code(code_hash(&world, &DELEGATE)));
            for gas in [cost, cost + 1] {
                assert_eq!(
                    run_with_warm_accounts::<Bpo2>(&world, &code, gas, false, warm),
                    (Halt::Child, reads.clone()),
                    "opcode {op:#04x}, delegate access {delegate_cost}, {gas} gas"
                );
            }
            world.unavailable_account = Some(DELEGATE);
        }
    }
}

#[test]
fn read_order_bpo2_a_target_delegating_to_itself_is_its_own_warm_delegate() {
    // SELF designates itself. The call's own access warms it before its designation is
    // resolved, so the delegate's access is the warm 100 on top of the cold 2,600, as in the
    // spec, where the target joins the accessed addresses before the delegation is priced.
    const SELF: Address = Address([0x5e; 20]);
    let mut indicator = vec![0xef, 0x01, 0x00];
    indicator.extend_from_slice(&SELF.0);
    let world = world().with(SELF, 0, &indicator);
    let reads = vec![Read::Account(SELF), Read::Code(code_hash(&world, &SELF))];
    for op in [0xf1, 0xf2, 0xf4, 0xfa] {
        let code = call(op, &SELF, 0, 0);
        let cost = pushes(op) + 2_600 + 100;
        assert_eq!(
            run::<Bpo2>(&world, &code, cost - 1, false),
            (OUT_OF_GAS, reads.clone()),
            "opcode {op:#04x}"
        );
        for gas in [cost, cost + 1] {
            let (halt, run_reads) = run::<Bpo2>(&world, &code, gas, false);
            assert_eq!(halt, Halt::Child, "opcode {op:#04x} with {gas} gas");
            assert_eq!(run_reads[..2], reads[..], "opcode {op:#04x} with {gas} gas");
        }
    }
}

#[test]
fn read_order_bpo2_a_precompile_target_is_warm_and_read_once_its_access_fits() {
    // Precompiles are warm from the transaction's start: a call to one costs the warm 100,
    // short of which nothing is read; with it, the precompile's account is read and the call
    // set up (the frames run the precompile).
    const IDENTITY: Address = Address([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4]);
    let world = world();
    for op in [0xf1, 0xf2, 0xf4, 0xfa] {
        let code = call(op, &IDENTITY, 0, 0);
        let cost = pushes(op) + 100;
        assert_eq!(
            run::<Bpo2>(&world, &code, cost - 1, false),
            (OUT_OF_GAS, vec![]),
            "opcode {op:#04x}"
        );
        for gas in [cost, cost + 1] {
            assert_eq!(
                run::<Bpo2>(&world, &code, gas, false),
                (Halt::Child, vec![Read::Account(IDENTITY)]),
                "opcode {op:#04x} with {gas} gas"
            );
        }
    }
}

#[test]
fn read_order_bpo2_value_call_prices_new_account_after_reading() {
    let world = world();
    let code = call(0xf1, &BENEFICIARY, 1, 0);
    let gas = pushes(0xf1) + 2_600 + 9_000 + 25_000;
    for (gas, halt) in [
        (gas - 1, OUT_OF_GAS),
        (gas, Halt::Child),
        (gas + 1, Halt::Child),
    ] {
        assert_eq!(
            run::<Bpo2>(&world, &code, gas, false),
            (halt, vec![Read::Account(BENEFICIARY)])
        );
    }
}

#[test]
fn read_order_bpo2_unaffordable_memory_expansion_skips_the_target() {
    let world = world();
    let code = call(0xf1, &TARGET, 0, u32::MAX);
    assert_eq!(
        run::<Bpo2>(&world, &code, 100_000, false),
        (OUT_OF_GAS, vec![])
    );
}

#[test]
fn read_order_amsterdam_call_family_failing_check_gas_reads_nothing() {
    let world = world();
    for op in [0xf1, 0xf2, 0xf4, 0xfa] {
        let code = call(op, &TARGET, 0, 0);
        assert_eq!(
            run::<Amsterdam>(&world, &code, pushes(op) + 2_000, false),
            (OUT_OF_GAS, vec![])
        );
    }
}

#[test]
fn read_order_amsterdam_call_short_of_its_memory_reads_nothing() {
    let world = world();
    let code = call(0xf1, &TARGET, 0, u32::MAX);
    let (halt, reads) = run::<Amsterdam>(&world, &code, 100_000, false);
    assert_eq!((halt, reads), (OUT_OF_GAS, vec![]));
}

#[test]
fn read_order_amsterdam_call_failing_the_delegation_check_reads_the_target_only() {
    // 4,000 gas pays the target's cold access (3,000) but not the delegate's on top: the
    // target's code is read to find the delegation, the delegate is not.
    let world = world();
    let code = call(0xf1, &DELEGATED, 0, 0);
    let (halt, reads) = run::<Amsterdam>(&world, &code, pushes(0xf1) + 4_000, false);
    let expected = vec![
        Read::Account(DELEGATED),
        Read::Code(code_hash(&world, &DELEGATED)),
    ];
    assert_eq!((halt, reads), (OUT_OF_GAS, expected));
}

#[test]
fn read_order_the_recording_pre_state_sees_a_successful_call_read_everything() {
    // A control: with gas to spare, Amsterdam's CALL reads its target and its delegate too.
    let world = world();
    let code = call(0xf1, &DELEGATED, 0, 0);
    let (halt, reads) = run::<Amsterdam>(&world, &code, 100_000, false);
    assert_eq!(halt, Halt::Child);
    assert!(reads.contains(&Read::Account(DELEGATE)), "{reads:?}");
    assert_ne!(code_hash(&world, &DELEGATE), KECCAK_EMPTY);
}
