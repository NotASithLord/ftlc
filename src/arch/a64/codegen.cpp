// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "backend/backend.h"

#include "arch/a64/a64_asm.h"
#include "backend/funcalloc.h"
#include "ir/cfg.h"
#include "ir/passes.h"
#include "ir/util.h"
#include "support/parallel.h"

namespace Ftl::Backend {

using namespace IR;
using namespace A64;

namespace {
thread_local const char* codegen_fn = "?";

constexpr u32 X0 = 0, X8 = 8, T0 = 9, T1 = 10;
constexpr u32 S0 = 15, S1 = 16, S2 = 17;
constexpr u32 FS0 = 29, FS1 = 30, FS2 = 31;
constexpr i32 V = 32;

struct DataFix {
    u32 at;
    i32 index;
    i64 addend;
    bool is_string;
    RelocKind kind;
};
void mov_addr(A64Asm& a, Vec<DataFix>& fixes, u32 r, i32 index, bool is_string, bool tls, bool pie = false) {
    if ((target_os_macos || pie) && !tls) {
        fixes.push_back({u32(a.pos()), index, 0, is_string, RelocKind::A64AdrPage21});
        a.ins(0x90000000u | r);
        fixes.push_back({u32(a.pos()), index, 0, is_string, RelocKind::A64Lo12});
        return a.ins(add_imm(1, r, r, 0));
    }
    fixes.push_back({u32(a.pos()), index, 0, is_string, tls ? RelocKind::A64MovTpOff32 : RelocKind::A64MovAbs32});
    a.ins(movz(1, r, 0));
    a.ins(movk(1, r, 0, 1));
}
struct CallFix {
    u32 at;
    Function* target;
};
struct FuncCode {
    A64Asm a;
    Vec<DataFix> data;
    Vec<CallFix> calls;
    usize code_hash = 0;
    FuncCodeCache::Code cached;
};

bool is_fp(Ty t) { return t == Ty::F64 || t == Ty::F32; }
bool in_v(Ty t) { return is_fp(t) || is_vec_ty(t); }
u32 sf_of(Ty t) { return t == Ty::I32 || t == Ty::I16 || t == Ty::I8 ? 0 : 1; }
u32 dbl_of(Ty t) { return t == Ty::F64 ? 1 : 0; }
u32 log2_size(Ty t) { return u32(std::countr_zero(ty_size(t))); }
i32 next_arg(bool fp, u32 (&n)[3]) { return n[fp] < 8 ? i32(n[fp]++) : -1 - i32(n[2]++); }

const RegisterFile& a64_register_file() {
    static const RegisterFile rf = [] {
        RegisterFile f;
        f.order[RegisterFile::Int] = {9, 10, 11, 12, 13, 14, 8, 7, 6, 5, 4, 3, 2, 1, 0};
        for (i8 r = 19; r <= 28; ++r) f.order[RegisterFile::Int].push_back(r);
        for (i8 r = 16; r <= 28; ++r) f.order[RegisterFile::Float].push_back(i8(V + r));
        for (i8 r = 7; r >= 0; --r) f.order[RegisterFile::Float].push_back(i8(V + r));
        for (i8 r = 8; r <= 15; ++r) f.order[RegisterFile::Float].push_back(i8(V + r));
        f.vector = ~RegMask{0} << V;
        f.caller_saved = (RegMask{1} << 19) - 1;
        for (i32 r = 0; r < 32; ++r)
            if (r < 8 || r > 15) f.caller_saved |= RegMask{1} << (V + r);
        for (u8 c = 0; c < RegisterFile::NumClasses; ++c) {
            for (i8 r : f.order[c]) f.all.push_back(r), f.masks[c] |= RegMask{1} << r;
            f.all_mask |= f.masks[c];
        }
        return f;
    }();
    return rf;
}

enum class Fold : u8 { None, Remat, Fused, Address, Index, Operand, Page, Low };
bool reads_operands(Fold k) { return k != Fold::None && k != Fold::Remat; }

bool add_imm_ok(i64 v) { return (v >= 0 && v < 4096) || (v >= 0 && v < (1 << 24) && (v & 0xFFF) == 0); }

class FuncGen : public FuncAlloc<FuncGen> {
    friend class FuncAlloc<FuncGen>;

   public:
    FuncGen(Function& f, const Module& m, FuncCode& out, const CodegenOptions& opts, bool long_branches)
        : FuncAlloc(f, false), mod_(m), out_(out), a_(out.a), optimized_(opts.optimize), long_(long_branches),
          pie_(opts.pie), pac_ret_(opts.a64_pac), bti_(opts.a64_bti), ssp_level_(opts.stack_protector),
          ssp_fail_(opts.stack_chk_fail) {
        rf_ = &a64_register_file();
    }

    bool out_of_range = false;

    void run() {
        compact_ids(f_);
        prepare();
        opt_ = optimized_ && f_.blocks.size() > 1 && !lone_switch();
        analyze();
        allocate();
        if (opt_) promote_spilled_uses();
        layout_frame();
        shrink_wrap();
        emit();
    }

   private:
    struct Fix {
        usize at;
        i32 block;
        u32 word;
        u8 bits;
    };
    const Module& mod_;
    FuncCode& out_;
    A64Asm& a_;
    bool optimized_, long_;
    bool pie_ = false, pac_ret_ = false, bti_ = false;
    int ssp_level_ = 0;
    Function* ssp_fail_ = nullptr;
    bool ssp_ = false;
    i64 canary_off_ = 0;
    Vec<u8> jt_target_;
    Vec<Fold> skip_;
    usize at_ = 0;
    Vec<bool> post_;
    Vec<bool> ccmp_;
    Vec<bool> chain_;
    Vec<Fix> fixes_;
    Vec<usize> block_pos_;
    Vec<i64> alloca_off_;
    i64 spill_off_ = 0, slot_ = 8;
    u64 upper_ = 0, lower_ = 0;
    u32 align_ = 16;
    bool frame_ = false, record_ = true;
    bool may_tail_ = false;
    bool facts_ = false, has_call_ = false, needs_fp_ = false, stack_params_ = false;
    Inst* tail_ret_ = nullptr;
    bool small_ = false;
    Vec<u32> saved_int_, saved_fp_;

    bool folded(usize id) const { return skip_[id] != Fold::None; }
    template <class F>
    void for_each_use(Inst* i, F&& fn) {
        for_each_use_by(i, [&](Inst*, Inst* o) { fn(o); });
    }
    template <class F>
    void for_each_use_by(Inst* i, F&& fn) {
        if (i->op == Op::CallHi) return;
        for (Inst* o : i->ops) {
            Fold s = skip_[o->id];
            if (s == Fold::None) fn(i, o);
            else if (reads_operands(s)) for_each_use_by(o, fn);
        }
    }
    static bool calls(const Inst* i) {
        return i->op == Op::Call || i->op == Op::Syscall || (i->op == Op::MemCopy && i->imm >= 128);
    }
    static bool fixed_reg_op(Op op) { return op == Op::Call || op == Op::Syscall || op == Op::MemCopy; }
    RegMask allowed_regs(Ty t, const RegMask* cls) const {
        if (is_vec_ty(t)) return cls[RegisterFile::Float] & ~(RegMask{0xFF} << (V + 8));
        return is_fp(t) ? cls[RegisterFile::Float] : cls[RegisterFile::Int];
    }
    static bool cheap_remat(const Inst* o) {
        if (o->op != Op::Const) return false;
        u32 sf = o->ty == Ty::I64;
        u64 v = sf ? u64(o->imm) : u32(o->imm);
        int zero = 0, ones = 0, halves = sf ? 4 : 2;
        for (int k = 0; k < halves; ++k) zero += (v >> 16 * k & 0xFFFF) == 0, ones += (v >> 16 * k & 0xFFFF) == 0xFFFF;
        return zero >= halves - 1 || ones >= halves - 1 || bitmask_imm(v, sf) >= 0;
    }
    bool takes_imm(const Inst* u, const Inst* c) const { return !opt_ || imm_use(u, c); }
    void def_hints(Inst* i, LiveInterval& iv, Block*, usize) {
        if ((i->op == Op::Copy || i->op == Op::Trunc || i->op == Op::ZExt) && !folded(i->ops[0]->id))
            iv.add_hint(i->ops[0]->id);
        if (calls(i) && i->op != Op::MemCopy) iv.fixed_hint = i8(is_fp(i->ty) ? V : 0);
        if (i->op == Op::CallHi) iv.fixed_hint = i8(result_reg(i->ops[0], i));
    }
    void operand_hints(Inst* i) {
        auto hint = [&](Inst* o, i32 r) {
            if (!folded(o->id) && intervals_[o->id].fixed_hint < 0) intervals_[o->id].fixed_hint = i8(r);
        };
        if (i->op == Op::Ret)
            for (usize k = 0; k < i->ops.size() && k < 2; ++k) hint(i->ops[k], result_reg(i->ops[0], k ? i->ops[1] : nullptr));
        if (i->op == Op::Call) {
            u32 n[3] = {};
            for (Inst* o : i->ops)
                if (i32 r = next_arg(is_fp(o->ty), n); r >= 0) hint(o, is_fp(o->ty) ? V + r : r);
        }
    }
    void arg_hints() {
        Vec<i32> reg(f_.params.size(), -1);
        u32 n[3] = {};
        for (usize k = 0; k < f_.params.size(); ++k)
            if (i32 r = next_arg(is_fp(f_.params[k]), n); r >= 0) reg[k] = is_fp(f_.params[k]) ? V + r : r;
        for (Inst* i : f_.blocks[0]->insts)
            if (i->op == Op::Arg && usize(i->imm) < reg.size() && reg[i->imm] >= 0)
                intervals_[i->id].fixed_hint = i8(reg[i->imm]);
    }
    f32 spill_cost(i32 v) {
        Inst* d = inst_of_[v];
        f32 c = d && d->block && d->op != Op::Phi ? 0.5f * block_freq(d->block) : 0;
        for_each_reader(v, [&](const Block* b, const Inst*) { c += block_freq(b); });
        return c;
    }
    template <class F>
    void for_each_reader(i32 v, F&& fn, int depth = 0) {
        for (Inst* u : uses_[v]) {
            if (!u->block || u->op == Op::Phi) continue;
            if (reads_operands(skip_[u->id]) && depth < 8) for_each_reader(u->id, fn, depth + 1);
            else fn(u->block, u);
        }
    }
    template <class F>
    void split_uses(i32 v, F&& add) {
        const Inst* d = inst_of_[v];
        for_each_reader(v, [&](const Block* b, const Inst* u) {
            if (d && d->op == Op::Const && imm_use(u, d)) return;
            add(b);
        });
    }
    bool lone_switch() const {
        return any_of(f_.blocks, [](const Block* b) {
            return b->succs.size() == 1 && b->terminator() && b->terminator()->op == Op::Switch;
        });
    }
    static bool is_xmm_ty(Ty t) { return in_v(t); }
    static bool reads_slot_operand(const Inst*, const Inst*) { return false; }
    static const Block* edge_owner(const Block* p, const Block* s) { return p->succs.size() != 1 ? s : p; }
    static bool table_target(i32) { return false; }
    static bool is_table_root(const Block*) { return false; }
    static bool table_touch(const Block*) { return false; }
    static constexpr bool follow_outer_part = true;
    static bool rematerializable(const Inst* i) {
        return i->op == Op::Const || i->op == Op::FConst || i->op == Op::GlobalAddr || i->op == Op::StrAddr;
    }
    enum RematKind : u8 { RematValue = 1, RematChild = 2 };
    void finish_allocation() {
        for (i32 l : loc_)
            if (l >= 0) used_mask_ |= RegMask{1} << l;
        remat_.assign(usize(f_.next_id), 0);
        for (Inst* i : insts_of(f_))
            if (rematerializable(i) && skip_[i->id] == Fold::None && is_slot(loc_[i->id]))
                skip_[i->id] = Fold::Remat, remat_[i->id] = RematValue;
        if (!opt_) return;
        if (any_split_)
            for (const auto& list : region_children_)
                for (auto& [v, c] : list) {
                    usize u = usize(v);
                    const Inst* i = inst_of_[u];
                    if (!remat_[u] && is_slot(loc_[c]) && loc_[u] >= 0 && skip_[u] == Fold::None && i
                        && rematerializable(i))
                        remat_[u] = RematChild;
                }
        assign_call_saves();
        find_def_slots();
    }
    void assign_call_saves() {
        call_saves_.clear();
        first_save_slot_ = n_spills_;
        if (call_positions_.empty()) return;
        const Vec<i32>& c = call_positions_;
        for (usize v = 0; v < intervals_.size(); ++v) {
            const LiveInterval& iv = intervals_[v];
            if (!iv.saved || loc_[v] < 0) continue;
            if (call_saves_.empty()) call_saves_.assign(c.size(), {});
            i32 slot = n_spills_++;
            usize root = v;
            while (intervals_[root].parent >= 0) root = usize(intervals_[root].parent);
            Inst* k = inst_of_[root];
            save_vals_.push_back(k);
            if (k && !rematerializable(k)) k = nullptr;
            Vec<i32> stored_in;
            for (const LiveRange& r : iv.ranges)
                for (auto it = std::lower_bound(c.begin(), c.end(), r.from); it != c.end() && *it < r.to; ++it) {
                    usize j = usize(it - c.begin());
                    call_saves_[j].push_back({k, slot, i8(loc_[v])});
                    if (iv.parent >= 0 || k) continue;
                    i32 bj = call_block_[j];
                    bool stored = any_of(stored_in, [&](i32 q) {
                        return dom(f_.blocks[q], f_.blocks[bj]);
                    });
                    call_saves_[j].back().dom_saved = stored;
                    if (!stored && stored_in.size() < 8) stored_in.push_back(bj);
                }
        }
    }
    const Vec<CallSave>* saves_at(const Inst* i) const {
        if (call_saves_.empty()) return nullptr;
        auto it = std::ranges::lower_bound(call_positions_, pos_[i->id]);
        return &call_saves_[it - call_positions_.begin()];
    }
    void save_before_call(const Inst* i) {
        if (const Vec<CallSave>* s = saves_at(i))
            for (const CallSave& cs : *s)
                if (!cs.konst && (!cs.dom_saved || wrap_)) move(-1 - cs.slot, cs.reg, saved_val(cs));
    }
    void restore_after_call(const Inst* i) {
        if (const Vec<CallSave>* s = saves_at(i))
            for (const CallSave& cs : *s) move(cs.reg, cs.konst ? no_loc : -1 - cs.slot, cs.konst ? cs.konst : saved_val(cs));
    }
    const Inst* saved_val(const CallSave& cs) const { return save_vals_[cs.slot - first_save_slot_]; }
    Vec<const Inst*> save_vals_;

    bool tail_call(const Inst* c) const {
        if (c->op != Op::Call || !may_tail_ || !c->block) return false;
        const Vec<Inst*>& v = c->block->insts;
        usize k = v.size();
        while (k > 0 && v[k - 1]->dead) --k;
        if (k < 2 || v[k - 1]->op != Op::Ret) return false;
        const Inst* r = v[--k];
        while (k > 0 && v[k - 1]->dead) --k;
        if (!k || v[k - 1] != c || !(r->ops.empty() || (r->ops.size() == 1 && r->ops[0] == c))) return false;
        if (target_os_macos && c->callee && c->callee->undefined && c->ty == Ty::I32) return false;
        u32 n[3] = {};
        for (const Inst* o : c->ops) next_arg(is_fp(o->ty), n);
        return n[2] == 0;
    }
    bool wants_canary() const {
        if (!ssp_level_ || !ssp_fail_ || f_.name == "__ftl_ssp_init" || f_.name == "__stack_chk_fail") return false;
        if constexpr (target_os_macos) {
            if (f_.is_runtime && (f_.name == target_start_hook || f_.name == "__ftl_host_thread"
                                  || f_.name == "__ftl_host_signal"))
                return false;
        }
        if (ssp_level_ == 3) return true;
        for (const Inst* i : f_.blocks[0]->insts)
            if (i->op == Op::Alloca && (ssp_level_ == 2 || (i->imm >= 8 && i->align() <= 1))) return true;
        return false;
    }
    void frame_facts() {
        if (facts_) return;
        facts_ = true;
        ssp_ = wants_canary();
        if (ssp_) needs_fp_ = true;
        bool alloca = false;
        for (Inst* i : insts_of(f_)) {
            if (i->dead) continue;
            auto tls = [&](const Inst* g) { return tls_global(g); };
            if (is_asm(i, AsmOp::ReturnAddr) || is_asm(i, AsmOp::FrameAddr) || tls(i) || any_of(i->ops, tls))
                needs_fp_ = true;
            if (i->op == Op::Alloca) align_ = max(align_, i->align()), alloca = true;
        }
        may_tail_ = !alloca && !f_.calls_setjmp;
        u32 n[3] = {};
        for (Ty t : f_.params) next_arg(is_fp(t), n);
        stack_params_ = n[2] > 0;
        for (Inst* i : insts_of(f_))
            if (!i->dead && i->op == Op::Call && !tail_call(i)) has_call_ = true;
    }
    bool stack_params() { return frame_facts(), stack_params_; }
    bool frame_can_move() { return frame_facts(), has_call_ && wrappable(); }
    bool wrappable() const { return opt_ && !stack_params_ && !needs_fp_ && !f_.calls_setjmp; }
    bool reads_frame(const Inst* i) const {
        return any_of(i->ops, [&](const Inst* o) {
            return o->op == Op::Alloca || (o != i && reads_operands(skip_[o->id]) && reads_frame(o));
        });
    }
    Vec<u8> blocks_needing_frame(bool locations) {
        frame_facts();
        usize nb = f_.blocks.size();
        Vec<u8> need(nb, 0);
        for (Block* b : f_.blocks) {
            need[b->id] = any_of(b->insts, [&](const Inst* i) {
                if (i->dead) return false;
                if (i->op == Op::Call) return !tail_call(i);
                if (i->op == Op::Phi) return false;
                return (skip_[i->id] == Fold::None && (i->op == Op::Alloca || reads_frame(i)));
            });
            for (Block* s : b->succs) {
                usize k = pred_index(s, b);
                for (const Inst* phi : s->phis())
                    if (phi->ops[k]->op == Op::Alloca) need[b->id] = need[s->id] = 1;
            }
        }
        if (!locations) return need;
        auto frame_loc = [&](i32 l) { return l != no_loc && (l < 0 || rf_->preserved(l)); };
        auto slotless = [&](usize v) {
            if (v < remat_.size()) return remat_[v] == RematValue;
            i32 p = intervals_[v].parent;
            while (usize(p) >= remat_.size() && p >= 0) p = intervals_[p].parent;
            return p >= 0 && remat_[p] != 0;
        };
        Vec<i32> depth(nb + 1, 0);
        for (usize v = 0; v < intervals_.size(); ++v) {
            if (!frame_loc(loc_[v]) || (loc_[v] < 0 && !remat_.empty() && slotless(v))) continue;
            for (const LiveRange& r : intervals_[v].ranges) {
                usize first = usize(std::ranges::upper_bound(block_from_, r.from) - block_from_.begin());
                first = first ? first - 1 : 0;
                usize past = usize(std::ranges::lower_bound(block_from_, r.to) - block_from_.begin());
                if (first < past) ++depth[first], --depth[past];
            }
        }
        for (i32 k = 0, run = 0; k < i32(nb); ++k)
            if ((run += depth[k]) > 0) need[k] = 1;
        for (usize k = 0; k < call_saves_.size(); ++k)
            for (const CallSave& cs : call_saves_[k])
                if (!cs.konst) need[call_block_[k]] = 1;
        Vec<PMove> moves;
        for (Block* b : f_.blocks)
            for (Block* s : b->succs) {
                moves.clear();
                split_moves(b, s, moves);
                for (const Inst* phi : s->phis()) {
                    if (frame_loc(loc_[phi->id])) need[b->id] = 1;
                    if (b->succs.size() != 1) need[s->id] = 1;
                }
                if (!moves.empty()) need[edge_owner(b, s)->id] = 1;
            }
        for (usize b = 0; b < block_segs_.size(); ++b)
            if (!block_segs_[b].empty() || !pre_loads_[b].empty()) need[b] = 1;
        for (usize b = 0; b < entry_loads_.size(); ++b)
            if (!entry_loads_[b].empty()) need[b] = 1;
        return need;
    }
    Vec<u8> wrap_roots_, framed_blocks_, restore_at_;
    bool wrap_ = false, framed_ = false;
    void shrink_wrap() {
        framed_ = frame_;
        if (!frame_ || !wrappable()) return;
        Vec<u8> in;
        Vec<Block*> roots;
        bool def_slots = exchange(any_def_slot_, false);
        if (!wrap_regions(blocks_needing_frame(true), in, roots)) return void(any_def_slot_ = def_slots);
        wrap_ = true, framed_blocks_ = std::move(in);
        wrap_roots_.assign(f_.blocks.size(), 0), restore_at_.assign(f_.blocks.size(), 0);
        for (const Block* r : roots) wrap_roots_[r->id] = 1;
        for (auto [x, y] : exits_) restore_at_[edge_owner(x, y)->id] = 1;
    }

    void prepare() {
        expand_ovf(f_);
        if (optimized_) form_switches(f_);
        remove_unreachable(f_);
        if (any_of(f_.blocks, [](const Block* b) { return !b->insts.empty() && b->insts[0]->op == Op::Phi; })) {
            remove_trivial_phis(f_);
            split_critical_edges(f_);
        }
        if (optimized_) {
            Vec<Block*> layout = f_.blocks;
            compute_rpo(f_);
            compute_dominators(f_);
            number_dominators(f_);
            compute_loop_depth(f_);
            f_.blocks = std::move(layout);
        }
        number_blocks(f_);
        place_call_hi_insts(f_);
        f_.cfg_changed();
        if (optimized_) {
            compute_block_freq(f_);
            place_constants();
        }
    }

    void place_constants() {
        auto wanted = [](const Inst* c) {
            return c->op == Op::Const || c->op == Op::FConst || c->op == Op::GlobalAddr || c->op == Op::StrAddr;
        };
        if (f_.blocks.size() < 2) return;
        uses_.build(f_);
        usize nb = f_.blocks.size();
        struct Node {
            f32 below = 0;
            bool direct = false, on = false;
            i32 depth = 0, first = INT32_MAX;
            Inst* rep = nullptr;
        };
        Vec<Node> node(nb);
        Vec<Block*> work(1, f_.blocks[0]);
        while (!work.empty()) {
            Block* x = take_back(work);
            for (Block* c : x->dom_children) node[c->id].depth = node[x->id].depth + 1, work.push_back(c);
        }
        Vec<i32> at(usize(f_.next_id), 0);
        for (Block* b : f_.blocks)
            for (usize k = 0; k < b->insts.size(); ++k) at[b->insts[k]->id] = i32(k);
        struct New {
            Block* b;
            i32 at;
            Inst* c;
        };
        Vec<New> made;
        Vec<Block*> path;
        Vec<Pair<Inst*, usize>> sites;
        Vec<Inst*> cs;
        for (Inst* c : insts_of(f_))
            if (wanted(c) && !c->dead) cs.push_back(c);
        for (Inst* c : cs) {
            sites.clear(), path.clear();
            const Inst* last = nullptr;
            for (Inst* u : uses_[c->id]) {
                if (u == last || (c->op == Op::Const && imm_use(u, c))
                    || (c->op == Op::FConst && c->fimm == 0 && is_fcompare(u->op) && u->ops[1] == c && u->ops[0] != c))
                    continue;
                last = u;
                for (usize k = 0; k < u->ops.size(); ++k)
                    if (u->ops[k] == c) sites.push_back({u, k});
            }
            if (sites.empty()) continue;
            auto home = [](const Pair<Inst*, usize>& s) {
                return s.first->op == Op::Phi ? s.first->block->preds[s.second] : s.first->block;
            };
            Block* top = home(sites[0]);
            for (const auto& s : sites)
                for (Block* b = home(s); b != top;) {
                    if (node[b->id].depth >= node[top->id].depth) b = b->idom;
                    else top = top->idom;
                }
            while (top->idom && top->loop_depth > 0) top = top->idom;
            for (const auto& s : sites) {
                Block* b = home(s);
                node[b->id].direct = true;
                if (s.first->op != Op::Phi) node[b->id].first = std::min(node[b->id].first, at[s.first->id]);
                for (; !node[b->id].on; b = b->idom) {
                    node[b->id].on = true, path.push_back(b);
                    if (b == top) break;
                }
            }
            stable_sort(path, [&](const Block* x, const Block* y) {
                return node[x->id].depth > node[y->id].depth;
            });
            for (Block* b : path) {
                Node& n = node[b->id];
                if (n.direct || b->freq < n.below * 0.99f) n.direct = true, n.below = b->freq;
                if (b != top) node[b->idom->id].below += n.below;
            }
            for (usize k = path.size(); k-- > 0;) {
                Block* b = path[k];
                Node& n = node[b->id];
                n.rep = b != top ? node[b->idom->id].rep : nullptr;
                if (n.rep || !n.direct) continue;
                Inst* d = f_.new_inst(c->op, c->ty);
                d->imm = c->imm, d->mem = c->mem;
                n.rep = d;
                usize p = std::min(b->insts.size() - 1, usize(n.first));
                while (p > 0 && b->insts[p - 1]->op == b->insts[p]->op
                       && (b->insts[p]->op == Op::Load || b->insts[p]->op == Op::Store))
                    --p;
                made.push_back({b, i32(p), d});
            }
            for (const auto& s : sites) set_operand(s.first, s.second, node[home(s)->id].rep);
            for (Block* b : path) node[b->id] = {0, false, false, node[b->id].depth, INT32_MAX, nullptr};
        }
        if (made.empty()) return;
        stable_sort(made, [](const New& x, const New& y) {
            return x.b->id != y.b->id ? x.b->id < y.b->id : x.at > y.at;
        });
        for (const New& n : made) n.b->insert_at(usize(n.at), n.c);
        eliminate_dead_code(f_);
        f_.cross_valid = false;
    }

    bool imm_use(const Inst* u, const Inst* c) const {
        i64 v = c->imm;
        switch (u->op) {
            case Op::Phi:
            case Op::Call:
            case Op::Ret: return true;
            case Op::Add:
            case Op::Sub:
                return (u->ops[1] == c || u->op == Op::Add) && v != INT64_MIN
                    && (add_imm_ok(v) || add_imm_ok(-v));
            case Op::And:
            case Op::Or:
            case Op::Xor: return bitmask_imm(u64(v), sf_of(u->ty)) >= 0 || v == 0;
            case Op::Shl:
            case Op::Shr:
            case Op::Sar:
            case Op::Rotl: return u->ops[1] == c && u->ops[0] != c;
            case Op::Store: return u->ops[1] == c && v == 0;
            case Op::Select: return u->ops[0] != c && v == 0;
            default:
                return is_int_compare(u->op) && v != INT64_MIN && (add_imm_ok(v) || add_imm_ok(-v))
                    && u->ops[0] != u->ops[1];
        }
    }
    bool tls_global(const Inst* g) const { return g->op == Op::GlobalAddr && g->imm >= 0 && mod_.globals[g->imm].tls; }
    static bool cond_reader(const Inst* u, const Inst* i) {
        return u->op == Op::CondBr || (u->op == Op::Select && u->ops[0] == i && u->ops[1] != i && u->ops[2] != i);
    }
    static bool mem_user(const Inst* u, const Inst* a) {
        return (u->op == Op::Load || (u->op == Op::Store && u->ops[1] != a)) && u->ops[0] == a;
    }
    static u32 access_log2(const Inst* u) {
        Ty mem = u->mem != Ty::None ? u->mem : u->op == Op::Load ? u->ty : u->ops[1]->ty;
        return log2_size(mem);
    }
    void analyze() {
        usize n = usize(f_.next_id);
        skip_.assign(n, Fold::None);
        ccmp_.assign(n, false);
        post_.assign(n, false);
        chain_.assign(n, false);
        uses_.build(f_);
        alloca_off_.assign(n, 0);
        auto indexed = [&](const Inst* a) {
            return optimized_ && any_of(uses_[a->id], [&](const Inst* u) {
                return u->op == Op::Add && u->ty == Ty::I64 && u->ops[0] == a && u->ops[1] != a && u->ops[1]->op != Op::Const;
            });
        };
        auto made_in_place = [&](const Inst* i) {
            return (i->op == Op::Alloca && !indexed(i)) || !i->block
                || (!optimized_ && (i->op == Op::Const || i->op == Op::FConst || i->op == Op::GlobalAddr || i->op == Op::StrAddr));
        };
        auto fold_reader = [&](Inst* i, Fold k) {
            skip_[i->id] = k;
            for (const Inst* o : i->ops)
                if (o->block && o->block != i->block) f_.cross_valid = false;
        };
        for (Block* b : f_.blocks)
            for (Inst* i : b->insts) {
                if (i->dead) continue;
                if (is_vec_ty(i->ty)) slot_ = 16;
                if ((i->op == Op::Call || i->op == Op::Ret) && any_of(i->ops, [](const Inst* o) { return is_vec_ty(o->ty); }))
                    fatal("{}: vector arguments and results are not supported on arm64", codegen_fn);
                auto users = uses_[i->id];
                for (Inst* o : i->ops)
                    if (made_in_place(o)) skip_[o->id] = Fold::Remat;
                if (made_in_place(i)
                    || (i->op == Op::Const && std::ranges::all_of(users, [&](Inst* u) { return imm_use(u, i); }))
                    || (i->op == Op::FConst && i->fimm == 0 && std::ranges::all_of(users, [&](Inst* u) {
                           return is_fcompare(u->op) && u->ops[1] == i && u->ops[0] != i;
                       })))
                    skip_[i->id] = Fold::Remat;
                else if (is_compare(i->op) && !users.empty() && std::ranges::all_of(users, [&](Inst* u) {
                             return u->block == b
                                 && (cond_reader(u, i)
                                     || (u->op == Op::Add && u->ops[0] != u->ops[1] && users.size() == 1
                                         && skip_[u->ops[u->ops[0] == i]->id] != Fold::Fused));
                         }))
                    fold_reader(i, Fold::Fused);
            }
        for (Block* b : f_.blocks)
            for (Inst* i : b->insts) {
                auto users = uses_[i->id];
                if (i->dead || skip_[i->id] != Fold::None || !chain(i) || users.empty() || (users.size() == 1 && chain(users[0])))
                    continue;
                bool read = std::ranges::all_of(users, [&](Inst* u) { return u->block == b && cond_reader(u, i); });
                Inst* u = users[0];
                if (read || (users.size() == 1 && skip_[u->id] == Fold::Fused && (u->op == Op::Eq || u->op == Op::Ne) && u->ops[0] == i
                             && u->ops[1]->is_const(0)))
                    mark_chain(i);
                else
                    mark_chain(i), skip_[i->id] = Fold::None, chain_[i->id] = true;
            }
        auto sole_use = [&](const Inst* v, const Block* b) {
            return v->block == b && uses_[v->id].size() == 1 && skip_[v->id] == Fold::None;
        };
        for (Block* b : f_.blocks)
            for (Inst* i : b->insts) {
                if (i->dead || i->op != Op::Add || i->ty != Ty::I64) continue;
                auto users = uses_[i->id];
                Inst* base = i->ops[0];
                Inst* x = i->ops[1];
                bool anywhere = optimized_;
                if (anywhere) f_.cross_valid = false;
                if (users.empty() || !std::ranges::all_of(users, [&](Inst* u) { return (u->block == b || anywhere) && mem_user(u, i); })
                    || base == x || (skip_[base->id] != Fold::None && base->op != Op::Alloca))
                    continue;
                if (x->op == Op::Const) {
                    i64 k = x->imm;
                    if (skip_[x->id] == Fold::Remat
                        && std::ranges::all_of(users, [&](Inst* u) { return k >= -256 && k < (i64{4096} << access_log2(u)); }))
                        fold_reader(i, Fold::Address);
                    continue;
                }
                auto scales = [&](const Inst* s) {
                    return s->op == Op::Shl && s->ops[1]->op == Op::Const && s->ops[0] != s && std::ranges::all_of(uses_[s->id], [&](const Inst* a) {
                        return a->op == Op::Add && a->ty == Ty::I64 && a->ops[1] == s && a->ops[0] != s && !uses_[a->id].empty()
                            && skip_[a->ops[0]->id] == Fold::None
                            && std::ranges::all_of(uses_[a->id], [&](Inst* u) { return mem_user(u, a) && i64(access_log2(u)) == s->ops[1]->imm; });
                    });
                };
                if ((skip_[x->id] != Fold::None && !(skip_[x->id] == Fold::Index && scales(x))) || (base->op == Op::Alloca && skip_[base->id] != Fold::None)) continue;
                Inst* scaled = scales(x) && (anywhere || sole_use(x, b)) ? x : nullptr;
                Inst* index = scaled ? x->ops[0] : x;
                bool extended = (index->op == Op::SExt || index->op == Op::ZExt) && uses_[index->id].size() == 1
                    && skip_[index->id] == Fold::None && (anywhere || index->block == b);
                fold_reader(i, Fold::Address);
                if (scaled) fold_reader(scaled, Fold::Index);
                if (extended) fold_reader(index, Fold::Index);
            }
        for (Block* b : f_.blocks)
            for (Inst* g : b->insts) {
                if (g->dead || g->op != Op::GlobalAddr || g->imm < 0 || tls_global(g)
                    || skip_[g->id] != Fold::None || uses_[g->id].size() != 1)
                    continue;
                Inst* u = uses_[g->id][0];
                if (u->block == b && (mem_user(u, g) || (skip_[u->id] == Fold::Address && u->ops[0] == g && u->ops[1]->op == Op::Const)))
                    skip_[g->id] = Fold::Page;
            }
        auto low_reader = [&](const Inst* u, const Inst* t) {
            if (u->op == Op::Store) return u->ops[1] == t && u->ops[0] != t && u->mem != Ty::None && !is_fp(u->mem) && ty_size(u->mem) <= 4;
            if (is_int_compare(u->op)) return true;
            return u->ty == Ty::I32 && (u->op == Op::Add || u->op == Op::Sub || u->op == Op::Mul || u->op == Op::And || u->op == Op::Or
                                     || u->op == Op::Xor || u->op == Op::Shl || u->op == Op::Shr || u->op == Op::Sar);
        };
        for (Block* b : f_.blocks)
            for (Inst* i : b->insts) {
                auto users = uses_[i->id];
                if (i->dead || i->op != Op::Trunc || i->ty != Ty::I32 || skip_[i->id] != Fold::None || users.empty()
                    || skip_[i->ops[0]->id] != Fold::None)
                    continue;
                if (std::ranges::all_of(users, [&](const Inst* u) { return u->block == b && low_reader(u, i); }))
                    fold_reader(i, Fold::Low);
            }
        for (Block* b : f_.blocks)
            for (Inst* i : b->insts) {
                if (i->dead || i->op != Op::Select || (i->ty != Ty::I32 && i->ty != Ty::I64)) continue;
                Inst* x = i->ops[1];
                Inst* y = i->ops[2];
                auto arm = [&](const Inst* v) {
                    return (v->op == Op::Add || v->op == Op::Sub) && v->ty == i->ty && v != i->ops[0] && sole_use(v, b)
                        && std::ranges::all_of(v->ops, [&](const Inst* o) { return skip_[o->id] == Fold::None || skip_[o->id] == Fold::Remat; });
                };
                if (x != y && arm(x) && arm(y) && x->op != y->op && x->ops[0] == y->ops[0] && x->ops[1] == y->ops[1])
                    fold_reader(x, Fold::Operand), fold_reader(y, Fold::Operand);
            }
        auto plain = [&](const Inst* o) { return skip_[o->id] == Fold::None || skip_[o->id] == Fold::Remat; };
        for (Block* b : f_.blocks)
            for (Inst* i : b->insts) {
                if (i->dead || skip_[i->id] != Fold::None || chain_[i->id] || (i->ty != Ty::I32 && i->ty != Ty::I64)) continue;
                bool shift = (i->op == Op::Shl || i->op == Op::Shr || i->op == Op::Sar) && i->ops[1]->op == Op::Const;
                bool ext = (i->op == Op::SExt || i->op == Op::ZExt) && i->ty == Ty::I64;
                if ((i->op != Op::Mul && i->op != Op::And && i->op != Op::Not && !shift && !ext) || !sole_use(i, b)
                    || (i->ops.size() == 2 && i->ops[0] == i->ops[1]))
                    continue;
                Inst* u = uses_[i->id][0];
                if (i->op == Op::And) {
                    Inst* z = i->ops[i->ops[0]->is_const(1)];
                    bool neg = u->op == Op::Neg || (u->op == Op::Sub && u->ops[0]->is_const(0) && u->ops[1] == i);
                    bool bit = neg && (i->ops[0]->is_const(1) || i->ops[1]->is_const(1))
                        && (plain(z) || (skip_[z->id] == Fold::Operand && (z->op == Op::Shr || z->op == Op::Sar)));
                    if (bit || ((u->op == Op::Eq || u->op == Op::Ne) && u->ops[0] == i && u->ops[1]->is_const(0) && !ccmp_[u->id]
                                && plain(i->ops[0]) && plain(i->ops[1])))
                        fold_reader(i, Fold::Operand);
                    continue;
                }
                if (u->ty != i->ty || skip_[u->id] != Fold::None || u->ops.size() != 2 || u->ops[0] == u->ops[1]) continue;
                bool second = u->ops[1] == i;
                bool add_sub = u->op == Op::Add || (u->op == Op::Sub && second);
                bool logic = u->op == Op::And || u->op == Op::Or || u->op == Op::Xor;
                bool ok = i->op == Op::Mul ? add_sub : ext ? add_sub : i->op == Op::Not ? logic : add_sub || logic;
                Inst* other = u->ops[second ? 0 : 1];
                if (!ok || !plain(other)) continue;
                bool ubfx = u->op == Op::And && (i->op == Op::Shr || i->op == Op::Sar) && other->op == Op::Const && other->imm > 0
                    && std::has_single_bit(u64(other->imm) + 1);
                if (other->op == Op::Const && skip_[other->id] == Fold::Remat && !ubfx) continue;
                fold_reader(i, Fold::Operand);
                if (i->op == Op::Shl && add_sub && u64(i->ops[1]->imm) <= 4
                    && (i->ops[0]->op == Op::SExt || i->ops[0]->op == Op::ZExt) && sole_use(i->ops[0], b))
                    fold_reader(i->ops[0], Fold::Operand);
            }
        compute_positions();
        build_intervals(compute_live_out());
    }

    void layout_frame() {
        u64 out_area = 0;
        frame_facts();
        for (Inst* i : insts_of(f_)) {
            if (i->dead) continue;
            if (i->op == Op::Call) {
                u32 n[3] = {};
                for (Inst* o : i->ops) next_arg(is_fp(o->ty), n);
                out_area = max<u64>(out_area, 8 * n[2]);
            }
        }
        for (u32 r = 19; r <= 28; ++r)
            if (used_mask_ >> r & 1) saved_int_.push_back(r);
        for (u32 r = 8; r <= 15; ++r)
            if (used_mask_ >> (V + r) & 1) saved_fp_.push_back(r);
        u64 saved = 16 * ((saved_int_.size() + 1) / 2 + (saved_fp_.size() + 1) / 2);
        out_area = (out_area + 15) & ~u64{15};
        record_ = has_call_ || needs_fp_ || stack_params_ || align_ > 16;
        u64 rec = record_ ? 16 : 0;
        u64 base = align_ > 16 ? out_area : out_area + rec + saved, off = 0;
        if (ssp_) {
            // Place spills below allocas and the stack canary immediately above allocas so upward buffer
            // overflows from local arrays smash the canary before reaching saved registers or the caller frame.
            off = (off + slot_ - 1) & ~u64(slot_ - 1);
            spill_off_ = i64(base + off);
            off += u64(slot_ * n_spills_);
            for (Inst* i : insts_of(f_)) {
                if (i->dead || i->op != Op::Alloca) continue;
                u64 al = max<u64>(i->align(), 8);
                off = (off + al - 1) & ~(al - 1);
                alloca_off_[i->id] = i64(base + off);
                off += max<u64>(u64(i->imm), 1);
            }
            off = (off + 7) & ~u64{7};
            canary_off_ = i64(base + off);
            off += 8;
            u64 locals = (off + 15) & ~u64{15};
            if (locals >= u64{1} << 31) fatal("stack frame of '{}' exceeds 2 GiB", codegen_fn);
            upper_ = rec + saved + (align_ > 16 ? 0 : locals);
            lower_ = out_area + (align_ > 16 ? locals + align_ : 0);
            frame_ = true;
            return;
        }
        for (Inst* i : insts_of(f_)) {
            if (i->dead || i->op != Op::Alloca) continue;
            u64 al = max<u64>(i->align(), 8);
            off = (off + al - 1) & ~(al - 1);
            alloca_off_[i->id] = i64(base + off);
            off += max<u64>(u64(i->imm), 1);
        }
        off = (off + slot_ - 1) & ~u64(slot_ - 1);
        spill_off_ = i64(base + off);
        u64 locals = (off + u64(slot_ * n_spills_) + 15) & ~u64{15};
        if (locals >= u64{1} << 31) fatal("stack frame of '{}' exceeds 2 GiB", codegen_fn);
        upper_ = rec + saved + (align_ > 16 ? 0 : locals);
        lower_ = out_area + (align_ > 16 ? locals + align_ : 0);
        frame_ = has_call_ || needs_fp_ || locals > 0 || stack_params_ || saved > 0;
    }
    void sp_down(u64 n) {
        if (u64 pages = n >> 12; n > 4096) {
            a_.mov_imm(1, S1, pages);
            a_.ins(sub_imm(1, SP, SP, 1, 1));
            a_.ins(ldst_uimm(3, 0, false, ZR, SP, 0));
            a_.ins(subs_imm(1, S1, S1, 1));
            a_.ins(b_cond(NE, -12));
            n &= 0xFFF;
        }
        if (n == 4096) return a_.ins(sub_imm(1, SP, SP, 1, 1));
        if (n) a_.ins(sub_imm(1, SP, SP, u32(n)));
    }
    void add_off(u32 rd, u32 base, u64 off) {
        u32 lo = off & 0xFFF, hi = u32(off >> 12);
        if (off >= u64{1} << 24) {
            a_.mov_imm(1, S2, off);
            return a_.ins(add_ext(false, rd, base, S2, 3, 0));
        }
        if (hi) {
            a_.ins(add_imm(1, rd, base, hi, 1));
            base = rd;
        }
        if (lo || base != rd) a_.ins(add_imm(1, rd, base, lo));
    }
    void save_regs(bool load) {
        i32 at = record_ ? 16 : 0;
        u32 base = record_ ? FP : SP;
        for (bool fp : {false, true}) {
            const Vec<u32>& regs = fp ? saved_fp_ : saved_int_;
            for (usize k = 0; k < regs.size(); k += 2, at += 16)
                a_.ins(k + 1 < regs.size() ? ldstp(load, fp, 2, regs[k], regs[k + 1], base, at)
                                           : ldst_uimm(3, load, fp, regs[k], base, u32(at)));
        }
    }
    void load_canary(u32 dst) {
        if constexpr (target_os_macos) {
            auto g = find(mod_.globals, "__stack_chk_guard", &Global::name);
            if (g == mod_.globals.end())
                fatal("internal: a64: stack protector enabled without __stack_chk_guard in {}", codegen_fn);
            i32 idx = i32(g - mod_.globals.begin());
            out_.data.push_back({u32(a_.pos()), idx, 0, false, RelocKind::A64AdrPage21});
            a_.ins(0x90000000u | dst);
            out_.data.push_back({u32(a_.pos()), idx, 0, false, RelocKind::A64Lo12});
            a_.ins(ldst_uimm(3, 1, false, dst, dst, 0));
        } else {
            a_.ins(mrs_tpidr(dst));
            a_.ins(ldst_uimm(3, 1, false, dst, dst, 40));
        }
    }
    void prologue() {
        if (!frame_) return;
        if (!record_) {
            sp_down(upper_);
            return save_regs(false);
        }
        if (pac_ret_) a_.ins(paciasp());
        if (upper_ <= 504) {
            a_.ins(ldstp(false, false, 3, FP, LR, SP, -i32(upper_)));
        } else {
            sp_down(upper_ - 16);
            a_.ins(ldstp(false, false, 3, FP, LR, SP, -16));
        }
        a_.ins(mov_sp(FP, SP));
        save_regs(false);
        sp_down(lower_);
        if (align_ > 16) {
            a_.ins(mov_sp(S1, SP));
            a_.ins(logic_imm(Logic::And, 1, S1, S1, u32(bitmask_imm(~(u64{align_} - 1), 1))));
            a_.ins(mov_sp(SP, S1));
        }
        if (ssp_) {
            load_canary(S1);
            mem_access(3, 0, false, S1, SP, canary_off_);
        }
    }
    void epilogue(bool ret_too = true) {
        if (framed_ && !record_) {
            save_regs(true);
            add_off(SP, SP, upper_);
        } else if (framed_) {
            if (ssp_) {
                mem_access(3, 1, false, S0, SP, canary_off_);
                load_canary(S1);
                a_.ins(cmp_reg(1, S0, S1));
                a_.ins(b_cond(EQ, 8));
                out_.calls.push_back({u32(a_.pos()), ssp_fail_});
                a_.ins(bl(0));
            }
            if (lower_) a_.ins(mov_sp(SP, FP));
            save_regs(true);
            if (upper_ <= 504) {
                a_.ins(ldstp(true, false, 1, FP, LR, SP, i32(upper_)));
            } else {
                a_.ins(ldstp(true, false, 1, FP, LR, SP, 16));
                add_off(SP, SP, upper_ - 16);
            }
            if (pac_ret_) a_.ins(autiasp());
        }
        if (ret_too) a_.ins(ret());
    }

    static i32 result_reg(const Inst* first, const Inst* second) {
        if (!second) return is_fp(first->ty) ? V : 0;
        bool same = is_fp(first->ty) == is_fp(second->ty);
        return (is_fp(second->ty) ? V : 0) + (same ? 1 : 0);
    }
    Inst* next_inst(const Inst* i) const {
        const Vec<Inst*>& v = i->block->insts;
        if (at_ >= v.size() || v[at_] != i) fatal("internal: a64: next_inst of an instruction not being emitted");
        auto at = v.begin() + at_ + 1;
        while (at != v.end() && (*at)->dead) ++at;
        return at == v.end() ? nullptr : *at;
    }
    static bool is_slot(i32 l) { return l < 0 && l != no_loc; }
    i64 slot_off(i32 l) const { return spill_off_ + slot_ * (-1 - l); }
    i32 loc_of(const Inst* v) const { return skip_[v->id] == Fold::Remat ? no_loc : loc_[v->id]; }

    void mem_access(u32 size, u32 opc, bool fp, u32 rt, u32 base, i64 off) {
        u64 bytes = u64{1} << size;
        if (off >= 0 && off % i64(bytes) == 0 && off / i64(bytes) < 4096) {
            a_.ins(ldst_uimm(size, opc, fp, rt, base, u32(off)));
        } else if (off >= -256 && off < 256) {
            a_.ins(ldst_unscaled(size, opc, fp, rt, base, i32(off)));
        } else {
            a_.mov_imm(1, S2, u64(off));
            a_.ins(ldst_reg(size, opc, fp, rt, base, S2));
        }
    }
    void data_addr(u32 r, i32 index, bool is_string) { mov_addr(a_, out_.data, r, index, is_string, false, pie_); }
    void thread_ptr(u32 r, u32 t) {
        auto slot = find(mod_.globals, "__ftl_tls_slot", &Global::name);
        if (slot == mod_.globals.end())
            fatal("internal: a64: a thread-local object without __ftl_tls_slot in {}", codegen_fn);
        i32 g = i32(slot - mod_.globals.begin());
        a_.ins(mrs_tpidrro(r));
        a_.ins(logic_imm(Logic::And, 1, r, r, u32(bitmask_imm(~u64{7}, 1)))
        );
        out_.data.push_back({u32(a_.pos()), g, 0, false, RelocKind::A64AdrPage21});
        a_.ins(0x90000000u | t);
        out_.data.push_back({u32(a_.pos()), g, 0, false, RelocKind::A64Lo12});
        a_.ins(ldst_uimm(3, 1, false, t, t, 0));
        a_.ins(ldst_reg(3, 1, false, r, r, t));
    }
    void remat(const Inst* v, u32 r) {
        switch (v->op) {
            case Op::Alloca: return add_off(r, SP, u64(alloca_off_[v->id]));
            case Op::Const: return a_.mov_imm(sf_of(v->ty), r, u64(v->imm));
            case Op::FConst: return a_.mov_imm(1, r, fp_bits(v->fimm, v->ty == Ty::F32));
            case Op::StrAddr: return data_addr(r, i32(v->imm), true);
            case Op::GlobalAddr:
                if (tls_global(v)) {
                    u32 t = LR;
                    if constexpr (target_os_macos) {
                        thread_ptr(r, t);
                        mov_addr(a_, out_.data, t, i32(v->imm), false, true);
                        return a_.ins(add_ext(false, r, r, t, 6, 0));
                    }
                    mov_addr(a_, out_.data, r, i32(v->imm), false, true);
                    a_.ins(sxtw(r, r));
                    a_.ins(mrs_tpidr(t));
                    a_.ins(add_reg(1, r, r, t));
                    return;
                }
                return data_addr(r, i32(v->imm), false);
            default: fatal("internal: a64: {} is not made in place (in {})", op_name(v->op), codegen_fn);
        }
    }
    u32 R(const Inst* v, u32 scratch) {
        if (skip_[v->id] == Fold::Low) v = v->ops[0];
        if (v->op == Op::Const && v->imm == 0) return ZR;
        if (skip_[v->id] == Fold::Remat) {
            remat(v, scratch);
            return scratch;
        }
        i32 l = loc_[v->id];
        if (l >= V) {
            a_.ins(fmov_to_gpr(1, scratch, u32(l - V)));
            return scratch;
        }
        if (l >= 0) return u32(l);
        if (!is_slot(l)) fatal("internal: a64: %%%d (%s) has no location in %s", v->id, op_name(v->op), codegen_fn);
        mem_access(3, 1, false, scratch, SP, slot_off(l));
        return scratch;
    }
    u32 Rn(const Inst* v, u32 scratch) {
        u32 r = R(v, scratch);
        if (r != ZR) return r;
        a_.ins(movz(1, scratch, 0));
        return scratch;
    }
    u32 F(const Inst* v, u32 scratch) {
        i32 l = loc_of(v);
        if (l >= V) return u32(l - V);
        if (is_slot(l)) {
            mem_access(is_vec_ty(v->ty) ? 4 : 3, 1, true, scratch, SP, slot_off(l));
            return scratch;
        }
        a_.ins(fmov_from_gpr(1, scratch, R(v, S2)));
        return scratch;
    }
    u32 D(const Inst* i, u32 scratch) const {
        i32 l = loc_[i->id];
        if (l >= V) return u32(l - V);
        return l >= 0 ? u32(l) : scratch;
    }
    void done(const Inst* i, u32 r) {
        if (is_slot(loc_[i->id])) mem_access(is_vec_ty(i->ty) ? 4 : 3, 0, in_v(i->ty), r, SP, slot_off(loc_[i->id]));
    }
    bool live(const Inst* i) const { return loc_[i->id] != no_loc; }
    u32 made(const Inst* v, u32 scratch) {
        if (v->op == Op::Const && v->imm == 0) return ZR;
        remat(v, scratch);
        return scratch;
    }

    void move(i32 dst, i32 src, const Inst* val) {
        if (dst == src || dst == no_loc) return;
        if (is_vec_ty(val->ty)) {
            if (dst >= V && src >= V) return a_.ins(vmov(u32(dst - V), u32(src - V)));
            u32 r = u32(dst >= V ? dst - V : src >= V ? src - V : FS2);
            if (src < V) mem_access(4, 1, true, r, SP, slot_off(src));
            if (dst < V) mem_access(4, 0, true, r, SP, slot_off(dst));
            return;
        }
        if (dst >= 0) {
            if (src == no_loc) {
                if (dst >= V) a_.ins(fmov_from_gpr(1, u32(dst - V), made(val, S1)));
                else remat(val, u32(dst));
            } else if (is_slot(src)) {
                mem_access(3, 1, dst >= V, u32(dst >= V ? dst - V : dst), SP, slot_off(src));
            } else if (dst >= V && src >= V) {
                a_.ins(fp_unary(FpUnary::Mov, 1, u32(dst - V), u32(src - V)));
            } else if (dst >= V) {
                a_.ins(fmov_from_gpr(1, u32(dst - V), u32(src)));
            } else if (src >= V) {
                a_.ins(fmov_to_gpr(1, u32(dst), u32(src - V)));
            } else {
                a_.ins(mov_reg(1, u32(dst), u32(src)));
            }
            return;
        }
        u32 r = S1;
        bool vr = false;
        if (src == no_loc) r = made(val, S1);
        else if (is_slot(src)) mem_access(3, 1, false, S1, SP, slot_off(src));
        else if (src >= V) r = u32(src - V), vr = true;
        else r = u32(src);
        mem_access(3, 0, vr, r, SP, slot_off(dst));
    }
    void parallel(Vec<PMove>& moves) {
        sequence_moves(
            moves, [&](const PMove& m) { move(m.dst, m.src, m.val); },
            [&](Vec<PMove>& ms) {
                i32 park = in_v(ms[0].val->ty) ? V + i32(FS1) : i32(S0);
                move(park, ms[0].src, ms[0].val);
                redirect(ms, ms[0].src, park);
            });
    }
    void edge_moves(Block* p, Block* s, bool from_p) {
        Vec<PMove> moves;
        plan_moves(p, s, moves);
        for (PMove& m : moves)
            if (from_p && is_slot(m.src) && skip_[m.val->id] == Fold::None && loc_[m.val->id] >= 0) m.src = loc_[m.val->id];
        parallel(moves);
    }
    i32 loc_out(const Inst* v, Block* b) const {
        i32 l = any_split_ ? loc_at(v->id, b) : loc_[v->id];
        if (remat_[v->id]) return l >= 0 ? l : no_loc;
        return skip_[v->id] == Fold::Remat ? no_loc : l;
    }
    void plan_moves(Block* p, Block* s, Vec<PMove>& moves) {
        split_moves(p, s, moves);
        if (s->insts.empty() || s->insts[0]->op != Op::Phi) return;
        usize k = pred_index(s, p);
        if (k == SIZE_MAX) return;
        for (Inst* phi : s->phis()) {
            if (phi->dead) continue;
            i32 dst = any_split_ ? loc_at(phi->id, s) : loc_[phi->id], src = loc_out(phi->ops[k], p);
            if (dst != no_loc && src != dst) moves.push_back({dst, src, phi->ops[k]});
        }
    }

    void branch_to(Block* to, u32 word, u8 bits) {
        fixes_.push_back({a_.pos(), fwd_[to->id]->id, word, bits});
        a_.ins(word);
    }
    static bool moves_at_entry(const Block* b) { return b->preds.size() == 1 && b->preds[0]->succs.size() > 1; }
    Vec<Block*> fwd_;
    void find_forwarders() {
        usize nb = f_.blocks.size();
        auto empty = [&](Block* b) {
            if (b->id == 0 || b->insts.size() != 1 || b->insts[0]->op != Op::Br) return false;
            if (wrap_ && (wrap_roots_[b->id] || restore_at_[b->id])) return false;
            if (!pre_loads_.empty() && !pre_loads_[b->id].empty()) return false;
            if (!entry_loads_.empty() && !entry_loads_[b->id].empty()) return false;
            Vec<PMove> moves;
            plan_moves(b, b->succs[0], moves);
            if (moves_at_entry(b)) split_moves(b->preds[0], b, moves);
            return moves.empty();
        };
        fwd_.assign(nb, nullptr);
        Vec<u8> kept(nb, 0);
        for (Block* b : f_.blocks) {
            Block* t = b;
            usize steps = 0;
            while (empty(t) && !kept[t->id] && steps++ <= nb) t = t->succs[0];
            if (steps > nb) t = b, kept[b->id] = 1;
            fwd_[b->id] = t;
        }
    }
    bool forwards(const Block* b) const { return fwd_[b->id] != b; }
    Block* next_block(const Block* b) const {
        for (usize k = usize(b->id) + 1; k < f_.blocks.size(); ++k)
            if (!forwards(f_.blocks[k])) return f_.blocks[k];
        return nullptr;
    }
    void jump(Block* from, Block* to) {
        if (next_block(from) != fwd_[to->id]) branch_to(to, b(0), 26);
    }
    void cond_jump(Block* to, u32 word) {
        if (!long_) return branch_to(to, word, (word >> 25 & 0x3F) == 0x1B ? 14 : 19);
        a_.ins(word ^ ((word >> 24) == 0x54 ? 1u : 1u << 24) | 2u << 5);
        branch_to(to, b(0), 26);
    }
    static Cond cond_of(Op op) {
        static constexpr Cond ints[] = {EQ, NE, LT, LE, GT, GE, LO, LS, HI, HS}, fps[] = {EQ, NE, MI, LS, GT, GE};
        if (is_int_compare(op)) return ints[int(op) - int(Op::Eq)];
        return fps[int(op) - int(Op::FEq)];
    }
    Cond compare(Inst* c) {
        if (c->op == Op::And || c->op == Op::Or) return chain_flags(c);
        if ((c->op == Op::Eq || c->op == Op::Ne) && c->ops[1]->is_const(0) && skip_[c->ops[0]->id] == Fold::Fused
            && (c->ops[0]->op == Op::And || c->ops[0]->op == Op::Or)) {
            Cond cc = chain_flags(c->ops[0]);
            return c->op == Op::Ne ? cc : invert(cc);
        }
        Inst* x = c->ops[0];
        Inst* y = c->ops[1];
        if (is_fcompare(c->op)) {
            u32 d = dbl_of(x->ty);
            bool zero = y->op == Op::FConst && y->fimm == 0;
            u32 b = zero ? 0 : F(y, FS1), a = F(x, FS0);
            u32 w = c->op == Op::FEq || c->op == Op::FNe ? fcmp(d, a, b) : fcmpe(d, a, b);
            a_.ins(zero ? w | 8 : w);
            return cond_of(c->op);
        }
        if (skip_[x->id] == Fold::Operand) {
            Inst* a = x->ops[0];
            Inst* b = x->ops[1];
            if (a->op == Op::Const) swap(a, b);
            u32 sf = sf_of(x->ty);
            i32 n = b->op == Op::Const ? bitmask_imm(u64(b->imm), sf) : -1;
            u32 ra = R(a, S0);
            a_.ins(n >= 0 ? logic_imm(Logic::Ands, sf, ZR, ra, u32(n)) : logic_reg(Logic::Ands, sf, ZR, ra, R(b, S1)));
            return cond_of(c->op);
        }
        Cond cc = cond_of(c->op);
        u32 sf = sf_of(x->ty);
        if (x->op == Op::Const && y->op != Op::Const) swap(x, y), cc = cond_of(mirrored_compare(c->op));
        if ((c->op == Op::Eq || c->op == Op::Ne) && y->op == Op::Const && (sf ? y->imm : i32(y->imm)) == -1
            && skip_[x->id] == Fold::None && loc_[x->id] >= 0 && loc_[x->id] < V && a_.pos() >= block_pos_[c->block->id] + 4) {
            usize p = a_.pos() - 4;
            u32 w = u32(a_.code[p]) | a_.code[p + 1] << 8 | a_.code[p + 2] << 16 | u32(a_.code[p + 3]) << 24;
            if (w == sub_imm(sf, u32(loc_[x->id]), w >> 5 & 31, 1)) {
                a_.set(p, w | 1u << 29);
                return c->op == Op::Ne ? HS : LO;
            }
        }
        if (y->op == Op::Const) {
            i64 v = sf ? y->imm : i64(i32(y->imm));
            u32 rx = Rn(x, S0);
            if (add_imm_ok(v)) {
                a_.ins(v >= 4096 ? (cmp_imm(sf, rx, u32(v >> 12)) | 1u << 22) : cmp_imm(sf, rx, u32(v)));
                return cc;
            }
            if (v != INT64_MIN && add_imm_ok(-v)) {
                a_.ins(-v >= 4096 ? (cmn_imm(sf, rx, u32(-v >> 12)) | 1u << 22) : cmn_imm(sf, rx, u32(-v)));
                return cc;
            }
        }
        u32 rx = R(x, S0);
        a_.ins(cmp_reg(sf, rx, R(y, S1)));
        return cc;
    }
    bool alone(const Inst* a, const Inst* o) const {
        return o->block == a->block && uses_[o->id].size() == 1 && skip_[o->id] == Fold::None;
    }
    static Pair<Inst*, Inst*> links(const Inst* a) {
        Inst* l = a->ops[0];
        Inst* r = a->ops[1];
        if (!is_int_compare(r->op) && is_int_compare(l->op)) swap(l, r);
        return {l, r};
    }
    bool chain(const Inst* a, int depth = 0) const {
        if ((a->op != Op::And && a->op != Op::Or) || a->ty != Ty::I32 || a->ops[0] == a->ops[1] || depth > 16) return false;
        auto [l, r] = links(a);
        return alone(a, l) && alone(a, r) && is_int_compare(r->op) && (is_compare(l->op) || chain(l, depth + 1));
    }
    void mark_chain(Inst* a) {
        auto [l, r] = links(a);
        for (Inst* v : {a, l, r}) {
            skip_[v->id] = Fold::Fused, chain_[v->id] = false;
            for (const Inst* o : v->ops)
                if (o->block && o->block != a->block) f_.cross_valid = false;
        }
        ccmp_[r->id] = true;
        if (!is_compare(l->op)) mark_chain(l);
    }
    Cond chain_flags(Inst* a) {
        auto [l, r] = links(a);
        Cond first = is_compare(l->op) ? compare(l) : chain_flags(l);
        Inst* x = r->ops[0];
        Inst* y = r->ops[1];
        Cond cc = cond_of(r->op);
        if (x->op == Op::Const && y->op != Op::Const) swap(x, y), cc = cond_of(mirrored_compare(r->op));
        u32 sf = sf_of(x->ty);
        Cond when = a->op == Op::And ? first : invert(first);
        u32 nzcv = nzcv_failing(a->op == Op::And ? cc : invert(cc));
        u32 rx = R(x, S0);
        i64 v = y->op != Op::Const ? 1000 : sf ? y->imm : i64(i32(y->imm));
        if (v >= 0 && v < 32) a_.ins(ccmp_imm(sf, rx, u32(v), nzcv, when));
        else if (v < 0 && v > -32) a_.ins(ccmn_imm(sf, rx, u32(-v), nzcv, when));
        else a_.ins(ccmp_reg(sf, rx, R(y, S1), nzcv, when));
        return cc;
    }
    Cond condition(Inst* c) {
        if (skip_[c->id] == Fold::Fused) return compare(c);
        a_.ins(cmp_imm(sf_of(c->ty), Rn(c, S0), 0));
        return NE;
    }
    void jump_table(Inst* t) {
        Block* b = t->block;
        Inst* v = t->ops[0];
        u32 sf = sf_of(v->ty);
        JumpTargets jt = jump_targets(f_, t);
        u64 min = jt.min, range = jt.targets.size();
        u32 r = Rn(v, S0);
        i64 m = sf ? i64(min) : i64(i32(min));
        u32 idx = m == 0 ? r : S0;
        if (m == 0) {}
        else if (m > 0 && m < 4096) a_.ins(sub_imm(sf, S0, r, u32(m)));
        else if (m < 0 && m > -4096) a_.ins(add_imm(sf, S0, r, u32(-m)));
        else a_.mov_imm(sf, S1, min), a_.ins(sub_reg(sf, S0, r, S1));
        if (!f_.switches[t->imm].in_range) {
            if (range - 1 < 4096) a_.ins(cmp_imm(sf, idx, u32(range - 1)));
            else a_.mov_imm(sf, S1, range - 1), a_.ins(cmp_reg(sf, idx, S1));
            cond_jump(b->succs[0], b_cond(HI, 0));
        }
        a_.ins(adr(S1, 16));
        a_.ins(ldst_reg(2, 2, false, S2, S1, idx, true, sf ? 3 : 2));
        a_.ins(add_reg(1, S1, S1, S2));
        a_.ins(br(S1));
        usize table = a_.pos();
        for (Block* x : jt.targets) {
            fixes_.push_back({a_.pos(), fwd_[x->id]->id, u32(table), 32});
            a_.ins(0);
        }
    }
    void cond_branch(Inst* i) {
        Block* blk = i->block;
        Block* t = blk->succs[0];
        Block* f = blk->succs[1];
        Inst* c = i->ops[0];
        u32 word, inverse;
        Inst* zero_test = nullptr;
        Inst* sign_test = nullptr;
        if (skip_[c->id] == Fold::Fused && is_int_compare(c->op) && c->ops[1]->is_const(0)
            && skip_[c->ops[0]->id] != Fold::Operand && skip_[c->ops[0]->id] != Fold::Fused) {
            if (c->op == Op::Eq || c->op == Op::Ne || c->op == Op::Ule || c->op == Op::Ugt) zero_test = c->ops[0];
            else if ((c->op == Op::Slt || c->op == Op::Sge) && small_
                     && (c->ops[0]->ty == Ty::I32 || c->ops[0]->ty == Ty::I64))
                sign_test = c->ops[0];
        }
        Inst* bit_test = skip_[c->id] == Fold::Fused && (c->op == Op::Eq || c->op == Op::Ne) && c->ops[1]->is_const(0)
                && skip_[c->ops[0]->id] == Fold::Operand && small_
            ? c->ops[0] : nullptr;
        i32 bit = -1;
        if (bit_test) {
            Inst* a = bit_test->ops[0];
            Inst* m = bit_test->ops[1];
            if (a->op == Op::Const) swap(a, m);
            if (m->op == Op::Const && std::has_single_bit(u64(m->imm)) && (bit_test->ty == Ty::I64 || m->imm < (i64{1} << 31)))
                bit = std::countr_zero(u64(m->imm)), bit_test = a;
        }
        if (bit >= 0) {
            u32 r = R(bit_test, S0);
            word = c->op == Op::Eq ? tbz(r, u32(bit), 0) : tbz(r, u32(bit), 0) | 1u << 24;
            inverse = word ^ 1u << 24;
        } else if (zero_test) {
            u32 r = R(zero_test, S0), sf = sf_of(zero_test->ty);
            word = c->op == Op::Eq || c->op == Op::Ule ? cbz(sf, r, 0) : cbnz(sf, r, 0), inverse = word ^ 1u << 24;
        } else if (sign_test) {
            u32 r = R(sign_test, S0);
            word = tbz(r, sign_test->ty == Ty::I64 ? 63 : 31, 0) | (c->op == Op::Slt ? 1u << 24 : 0);
            inverse = word ^ 1u << 24;
        } else if (skip_[c->id] == Fold::Fused) {
            Cond cc = compare(c);
            word = b_cond(cc, 0), inverse = b_cond(invert(cc), 0);
        } else {
            u32 r = R(c, S0), sf = sf_of(c->ty);
            word = cbnz(sf, r, 0), inverse = cbz(sf, r, 0);
        }
        if (next_block(blk) == fwd_[t->id]) return cond_jump(f, inverse);
        cond_jump(t, word);
        jump(blk, f);
    }

    struct Addr {
        u32 base;
        i64 off = 0;
        i64 post = 0;
        i32 index = -1;
        u32 shift = 0;
        u32 extend = 3;
        i32 global = -1;
    };
    bool paged(const Inst* g) const {
        return g->op == Op::GlobalAddr && g->imm >= 0 && !tls_global(g)
            && (skip_[g->id] == Fold::Remat || skip_[g->id] == Fold::Page);
    }
    Addr page(const Inst* g, i64 k) {
        out_.data.push_back({u32(a_.pos()), i32(g->imm), k, false, RelocKind::A64AdrPage21});
        a_.ins(0x90000000u | S1);
        Addr r{S1};
        r.global = i32(g->imm), r.off = k;
        return r;
    }
    Inst* post_add(const Inst* a) const {
        if (!optimized_ || skip_[a->id] != Fold::None || uses_[a->id].size() != 2) return nullptr;
        Inst* u = uses_[a->id][0];
        Inst* add = uses_[a->id][1];
        if (add->op != Op::Add) swap(u, add);
        bool access = mem_user(u, a);
        if (!access || add->op != Op::Add || add->ops[0] != a || add->ops[1]->op != Op::Const || add->ty != Ty::I64
            || skip_[add->id] != Fold::None || add->block != u->block || pos_[add->id] <= pos_[u->id])
            return nullptr;
        i64 k = add->ops[1]->imm;
        i32 l = loc_[a->id];
        return k != 0 && !intervals_[a->id].saved && k >= -256 && k < 256 && l >= 0 && l < V && loc_[add->id] == l ? add : nullptr;
    }
    Addr address(Inst* a) {
        if (Inst* add = post_add(a)) {
            post_[add->id] = true;
            Addr r{u32(loc_[a->id])};
            r.post = add->ops[1]->imm;
            return r;
        }
        if (skip_[a->id] == Fold::Remat && a->op == Op::Alloca) return {SP, alloca_off_[a->id]};
        if (paged(a)) return page(a, 0);
        if (skip_[a->id] != Fold::Address) return {Rn(a, S1)};
        Inst* base = a->ops[0];
        Inst* x = a->ops[1];
        bool konst = x->op == Op::Const && skip_[x->id] == Fold::Remat;
        if (konst && paged(base)) return page(base, x->imm);
        Addr r = base->op == Op::Alloca && skip_[base->id] == Fold::Remat ? Addr{SP, alloca_off_[base->id]} : Addr{Rn(base, S1)};
        if (konst) {
            r.off += x->imm;
            return r;
        }
        if (skip_[x->id] == Fold::Index && x->op == Op::Shl) r.shift = u32(x->ops[1]->imm), x = x->ops[0];
        if (skip_[x->id] == Fold::Index) r.extend = x->op == Op::SExt ? 6 : 2, x = x->ops[0];
        r.index = i32(R(x, S2));
        return r;
    }
    void access(u32 size, u32 opc, bool fp, u32 rt, const Addr& m) {
        if (m.global >= 0) {
            bool aligned = mod_.globals[m.global].align >= (1u << size) && !(m.off & ((i64{1} << size) - 1));
            out_.data.push_back({u32(a_.pos()), m.global, m.off, false, RelocKind::A64Lo12});
            if (!aligned) a_.ins(add_imm(1, m.base, m.base, 0));
            return a_.ins(ldst_uimm(size, opc, fp, rt, m.base, 0));
        }
        if (m.post) {
            if (rt == m.base && !fp) fatal("internal: a64: post-index into its base");
            return a_.ins((ldst_uimm(size, opc, fp, rt, m.base, 0) & ~(1u << 24)) | (u32(m.post) & 0x1FF) << 12 | 1u << 10);
        }
        if (m.index < 0) return mem_access(size, opc, fp, rt, m.base, m.off);
        a_.ins(ldst_reg(size, opc, fp, rt, m.base, u32(m.index), m.shift != 0, m.extend));
    }

    void bit_mask(Inst* i, Inst* a) {
        u32 sf = sf_of(i->ty);
        Inst* z = a->ops[a->ops[0]->is_const(1)];
        u32 k = 0;
        if (skip_[z->id] == Fold::Operand) k = u32(z->ops[1]->imm) & (sf ? 63 : 31), z = z->ops[0];
        u32 d = D(i, S0);
        a_.ins(sbfm(sf, d, R(z, S0), k, k));
        done(i, d);
    }
    void int_binary(Inst* i) {
        if (i->op == Op::Sub && i->ops[0]->is_const(0) && skip_[i->ops[1]->id] == Fold::Operand && i->ops[1]->op == Op::And)
            return bit_mask(i, i->ops[1]);
        u32 sf = sf_of(i->ty);
        Inst* x = i->ops[0];
        Inst* y = i->ops[1];
        if (is_commutative(i->op) && x->op == Op::Const && y->op != Op::Const) swap(x, y);
        if (is_commutative(i->op) && (skip_[x->id] == Fold::Operand || skip_[x->id] == Fold::Fused)) swap(x, y);
        u32 d = D(i, S0);
        if (skip_[y->id] == Fold::Fused) {
            Cond cc = compare(y);
            u32 rx = R(x, S2);
            a_.ins(csinc(sf, d, rx, rx, invert(cc)));
            return done(i, d);
        }
        if (skip_[y->id] == Fold::Operand && y->op == Op::Mul) {
            u32 a = R(y->ops[0], S0), b = R(y->ops[1], S1), c = R(x, S2);
            a_.ins(i->op == Op::Add ? madd(sf, d, a, b, c) : msub(sf, d, a, b, c));
            return done(i, d);
        }
        if (i->op == Op::And && skip_[y->id] == Fold::Operand && (y->op == Op::Shr || y->op == Op::Sar) && x->op == Op::Const
            && x->imm > 0 && std::has_single_bit(u64(x->imm) + 1)) {
            u32 w = sf ? 64 : 32, k = u32(y->ops[1]->imm) & (w - 1);
            u32 n = u32(std::countr_one(u64(x->imm)));
            if (k + n <= w) {
                a_.ins(ubfm(sf, d, R(y->ops[0], S1), k, k + n - 1));
                return done(i, d);
            }
        }
        if (skip_[y->id] == Fold::Operand) {
            Inst* z = y->op == Op::Not || y->op == Op::SExt || y->op == Op::ZExt ? y : y->ops[0];
            if (skip_[z->id] == Fold::Operand && (z->op == Op::SExt || z->op == Op::ZExt)) {
                u32 rx = Rn(x, S0), rz = R(z->ops[0], S1), k = z == y ? 0 : u32(y->ops[1]->imm);
                a_.ins(add_ext(i->op == Op::Sub, d, rx, rz, z->op == Op::SExt ? 6 : 2, k));
                return done(i, d);
            }
            u32 rx = R(x, S0), rz = R(z == y ? y->ops[0] : z, S1);
            u32 kind = y->op == Op::Shl ? 0 : y->op == Op::Shr ? 1 : y->op == Op::Sar ? 2 : 0;
            u32 amt = y->op == Op::Not ? 0 : u32(y->ops[1]->imm) & (sf ? 63 : 31);
            Logic lop = i->op == Op::And ? Logic::And : i->op == Op::Or ? Logic::Orr : Logic::Eor;
            a_.ins(i->op == Op::Add   ? add_reg(sf, d, rx, rz, kind, amt)
                   : i->op == Op::Sub ? sub_reg(sf, d, rx, rz, kind, amt)
                                      : logic_reg(lop, sf, d, rx, rz, y->op == Op::Not, kind, amt));
            return done(i, d);
        }
        if (y->op == Op::Const) {
            i64 v = sf ? y->imm : i64(i32(y->imm));
            u32 w = sf ? 64 : 32;
            switch (i->op) {
                case Op::Add:
                case Op::Sub: {
                    if (v == INT64_MIN) break;
                    if (i->op == Op::Sub) v = -v;
                    if (!add_imm_ok(v) && !add_imm_ok(-v)) break;
                    u32 rx = Rn(x, S0);
                    bool neg = !add_imm_ok(v);
                    u64 a = u64(neg ? -v : v);
                    bool hi = a >= 4096;
                    u32 imm = u32(hi ? a >> 12 : a);
                    a_.ins(neg ? sub_imm(sf, d, rx, imm, hi) : add_imm(sf, d, rx, imm, hi));
                    return done(i, d);
                }
                case Op::And:
                case Op::Or:
                case Op::Xor: {
                    i32 n = bitmask_imm(u64(v), sf);
                    if (n < 0) break;
                    Logic op = i->op == Op::And ? Logic::And : i->op == Op::Or ? Logic::Orr : Logic::Eor;
                    a_.ins(logic_imm(op, sf, d, R(x, S0), u32(n)));
                    return done(i, d);
                }
                case Op::Shl:
                case Op::Shr:
                case Op::Sar:
                case Op::Rotl: {
                    u32 s = u32(v) & (w - 1);
                    u32 rx = R(x, S0);
                    a_.ins(i->op == Op::Shl   ? lsl_imm(sf, d, rx, s)
                           : i->op == Op::Shr ? lsr_imm(sf, d, rx, s)
                           : i->op == Op::Sar ? asr_imm(sf, d, rx, s)
                                              : ror_imm(sf, d, rx, (w - s) & (w - 1)));
                    return done(i, d);
                }
                default: break;
            }
        }
        u32 rx = R(x, S0), ry = R(y, S1);
        u32 w = 0;
        switch (i->op) {
            case Op::Add: w = add_reg(sf, d, rx, ry); break;
            case Op::Sub: w = sub_reg(sf, d, rx, ry); break;
            case Op::Mul: w = mul(sf, d, rx, ry); break;
            case Op::SDiv: w = sdiv(sf, d, rx, ry); break;
            case Op::UDiv: w = udiv(sf, d, rx, ry); break;
            case Op::SRem:
            case Op::URem:
                a_.ins(i->op == Op::SRem ? sdiv(sf, S2, rx, ry) : udiv(sf, S2, rx, ry));
                w = msub(sf, d, S2, ry, rx);
                break;
            case Op::And: w = logic_reg(Logic::And, sf, d, rx, ry); break;
            case Op::Or: w = logic_reg(Logic::Orr, sf, d, rx, ry); break;
            case Op::Xor: w = logic_reg(Logic::Eor, sf, d, rx, ry); break;
            case Op::Shl: w = lslv(sf, d, rx, ry); break;
            case Op::Shr: w = lsrv(sf, d, rx, ry); break;
            case Op::Sar: w = asrv(sf, d, rx, ry); break;
            case Op::Rotl:
                a_.ins(sub_reg(sf, S2, ZR, ry));
                w = rorv(sf, d, rx, S2);
                break;
            case Op::MulHS: w = smulh(d, rx, ry); break;
            case Op::MulHU: w = umulh(d, rx, ry); break;
            default: fatal("internal: a64: int_binary");
        }
        a_.ins(w);
        done(i, d);
    }

    Pair<const Inst*, i64> base_off(const Inst* a) const {
        if (skip_[a->id] == Fold::Address && a->ops[1]->op == Op::Const && skip_[a->ops[1]->id] == Fold::Remat
            && skip_[a->ops[0]->id] != Fold::Page)
            return {a->ops[0], a->ops[1]->imm};
        if (skip_[a->id] == Fold::None || (skip_[a->id] == Fold::Remat && a->op == Op::Alloca)) return {a, 0};
        return {nullptr, 0};
    }
    Inst* next_emitted(const Inst* i) const {
        const Vec<Inst*>& v = i->block->insts;
        if (at_ >= v.size() || v[at_] != i) fatal("internal: a64: next_emitted of an instruction not being emitted");
        for (usize k = at_ + 1; k < v.size(); ++k) {
            Inst* j = v[k];
            if (j->dead) continue;
            if (!seg_at_.empty() && !seg_at_[j->id].empty()) return nullptr;
            if (skip_[j->id] == Fold::None) return j;
        }
        return nullptr;
    }
    Inst* paired_ = nullptr;
    bool pair(Inst* i) {
        Inst* j = next_emitted(i);
        if (!j || j->op != i->op) return false;
        bool load = i->op == Op::Load;
        Inst* vi = load ? i : i->ops[1];
        Inst* vj = load ? j : j->ops[1];
        auto width = [&](const Inst* a, const Inst* v) -> i64 {
            Ty mem = a->mem == Ty::None ? v->ty : a->mem;
            if (mem != v->ty || (load && !live(a))) return 0;
            return mem == Ty::I64 || mem == Ty::F64 ? 8 : mem == Ty::I32 || mem == Ty::F32 ? 4 : 0;
        };
        i64 w = width(i, vi);
        if (!w || width(j, vj) != w || is_fp(vi->ty) != is_fp(vj->ty)) return false;
        auto [bi, oi] = base_off(i->ops[0]);
        auto [bj, oj] = base_off(j->ops[0]);
        if (!bi || bi != bj || (oj != oi + w && oj != oi - w) || bj == i) return false;
        i32 ri = load ? loc_[i->id] : loc_of(vi), rj = load ? loc_[j->id] : loc_of(vj);
        bool zi = !load && vi->is_const(0), zj = !load && vj->is_const(0);
        if ((!zi && ri < 0) || (!zj && rj < 0) || (load && ri == rj)) return false;
        bool down = oj < oi;
        u32 base;
        i64 off = down ? oj : oi;
        if (bi->op == Op::Alloca && skip_[bi->id] == Fold::Remat) base = SP, off += alloca_off_[bi->id];
        else if (i32 l = loc_of(bi); l >= 0 && l < V) base = u32(l);
        else return false;
        if (off % w || off < -64 * w || off > 62 * w || (load && (ri == i32(base) || rj == i32(base))))
            return false;
        bool fp = is_fp(vi->ty);
        auto reg = [&](i32 r, bool zero) { return zero ? ZR : u32(r >= V ? r - V : r); };
        u32 first = reg(ri, zi), second = reg(rj, zj);
        if (down) swap(first, second);
        a_.ins(w == 8 ? ldstp(load, fp, 2, first, second, base, i32(off))
                      : ldstp_w(load, fp, first, second, base, i32(off)));
        paired_ = j;
        return true;
    }
    void load(Inst* i) {
        Ty mem = i->mem == Ty::None ? i->ty : i->mem;
        Addr m = address(i->ops[0]);
        if (is_fp(mem)) {
            if (is_fp(i->ty)) {
                u32 d = D(i, FS0);
                access(log2_size(mem), 1, true, d, m);
                if (i->ty != mem) a_.ins(mem == Ty::F32 ? fcvt_d_s(d, d) : fcvt_s_d(d, d));
                return done(i, d);
            }
            u32 d = D(i, S0);
            access(log2_size(mem), 1, false, d, m);
            return done(i, d);
        }
        u32 size = log2_size(mem);
        if (in_v(i->ty)) {
            u32 d = D(i, FS0);
            access(size, 1, true, d, m);
            return done(i, d);
        }
        u32 opc = 1;
        if (i->mem_signed && size < 3) opc = i->ty == Ty::I64 ? 2 : (size < 2 ? 3 : 1);
        u32 d = D(i, S0);
        access(size, opc, false, d, m);
        done(i, d);
    }
    void store(Inst* i) {
        Inst* v = i->ops[1];
        Ty mem = i->mem == Ty::None ? v->ty : i->mem;
        if (is_vec_ty(v->ty)) {
            u32 r = F(v, FS0);
            return access(4, 0, true, r, address(i->ops[0]));
        }
        if (is_fp(mem) && v->op == Op::FConst && (skip_[v->id] == Fold::Remat || v->ty != mem)) {
            u64 bits = fp_bits(v->fimm, mem == Ty::F32);
            if (bits) a_.mov_imm(1, S0, bits);
            access(log2_size(mem), 0, false, bits ? S0 : ZR, address(i->ops[0]));
            return;
        }
        if (is_fp(mem) && is_fp(v->ty)) {
            u32 r = F(v, FS0);
            if (v->ty != mem) {
                a_.ins(mem == Ty::F32 ? fcvt_s_d(FS0, r) : fcvt_d_s(FS0, r));
                r = FS0;
            }
            access(log2_size(mem), 0, true, r, address(i->ops[0]));
            return;
        }
        if (is_fp(v->ty) && loc_of(v) >= V) {
            access(log2_size(mem), 0, true, u32(loc_of(v) - V), address(i->ops[0]));
            return;
        }

        u32 r = R(v, S0);
        access(log2_size(mem), 0, false, r, address(i->ops[0]));
    }
    void mem_copy(Inst* i) {
        i64 n = i->imm;
        u32 dst, src;
        if (n >= 128) {
            Vec<PMove> moves = {{static_cast<i32>(T0), loc_of(i->ops[0]), i->ops[0]},
                                {static_cast<i32>(T1), loc_of(i->ops[1]), i->ops[1]}};
            parallel(moves);
            a_.mov_imm(1, 12, u64(n / 32));
            usize loop = a_.pos();
            a_.ins(ldstp_q(true, 1, FS0, FS1, T1, 32));
            a_.ins(ldstp_q(false, 1, FS0, FS1, T0, 32));
            a_.ins(subs_imm(1, 12, 12, 1));
            a_.ins(b_cond(NE, i64(loop) - i64(a_.pos())));
            n %= 32;
            dst = T0, src = T1;
        } else {
            dst = Rn(i->ops[0], S1), src = Rn(i->ops[1], S2);
        }
        i64 o = 0;
        for (; o + 32 <= n; o += 32) {
            a_.ins(ldstp_q(true, 2, FS0, FS1, src, i32(o)));
            a_.ins(ldstp_q(false, 2, FS0, FS1, dst, i32(o)));
        }
        if (o + 16 <= n) {
            a_.ins(ldst_uimm(4, 1, true, FS0, src, u32(o)));
            a_.ins(ldst_uimm(4, 0, true, FS0, dst, u32(o)));
            o += 16;
        }
        for (u32 size = 3;; --size) {
            i64 w = i64{1} << size;
            for (; o + w <= n; o += w) {
                mem_access(size, 1, false, S0, src, o);
                mem_access(size, 0, false, S0, dst, o);
            }
            if (size == 0) break;
        }
    }

    void call(Inst* i) {
        if (!i->callee) fatal("internal: a64: call without a callee in {}", codegen_fn);
        save_before_call(i);
        Vec<PMove> moves;
        u32 n[3] = {};
        for (Inst* o : i->ops) {
            bool fp = is_fp(o->ty);
            i32 r = next_arg(fp, n);
            if (r >= 0) {
                moves.push_back({fp ? V + r : r, loc_of(o), o});
                continue;
            }
            i32 l = loc_of(o);
            if (l >= V) mem_access(3, 0, true, u32(l - V), SP, 8 * (-1 - r));
            else mem_access(3, 0, false, R(o, S0), SP, 8 * (-1 - r));
        }
        parallel(moves);
        Inst* r = next_inst(i);
        bool host_int = target_os_macos && i->callee->undefined && i->ty == Ty::I32;
        if (tail_call(i)) {
            epilogue(false);
            out_.calls.push_back({u32(a_.pos()), i->callee});
            a_.ins(b(0));
            tail_ret_ = r;
            return;
        }
        out_.calls.push_back({u32(a_.pos()), i->callee});
        a_.ins(bl(0));
        if (host_int) a_.ins(mov_reg(0, X0, X0));
        Inst* hi = next_inst(i);
        if (!hi || hi->op != Op::CallHi || hi->ops[0] != i || !live(hi)) hi = nullptr;
        Vec<PMove> results;
        if (i->ty != Ty::None && live(i)) results.push_back({loc_[i->id], result_reg(i, nullptr), i});
        if (hi) results.push_back({loc_[hi->id], result_reg(i, hi), hi});
        parallel(results);
        restore_after_call(i);
    }

    void asm_op(Inst* i) {
        AsmOp k = asm_kind(i);
        i64 arg = asm_arg(i);
        usize n = i->ops.size();
        Vec<PMove> moves;
        Vec<u32> fp_regs;
        for (usize j = 0; j < n && j < 7; ++j) {
            i32 r = k == AsmOp::Syscall ? (j == 0 ? i32(X8) : i32(j - 1)) : i32(j);
            if (is_fp(i->ops[j]->ty)) fp_regs.push_back(u32(r)), r += V;
            moves.push_back({r, loc_of(i->ops[j]), i->ops[j]});
        }
        parallel(moves);
        for (u32 r : fp_regs) a_.ins(fmov_to_gpr(1, r, r));
        if (k == AsmOp::Syscall) {
            if constexpr (target_os_macos)
                fatal("internal: a64: a system-call instruction on macOS (in {})", codegen_fn);
            a_.ins(svc0());
            return asm_result(i);
        }
        bool plain = (k == AsmOp::AtomicLoad || k == AsmOp::AtomicStore) && (arg & asm_plain_access);
        if (plain) arg &= ~i64{asm_plain_access};
        u32 size = arg == 1 ? 0 : arg == 2 ? 1 : arg == 4 ? 2 : 3;
        switch (k) {
            case AsmOp::Pause: a_.ins(yield()); break;
            case AsmOp::Trap: a_.ins(brk0() | 1000u << 5); break;
            case AsmOp::Isb: a_.ins(0xD5033FDFu); break;
            case AsmOp::Nop: a_.ins(nop()); break;
            case AsmOp::Mfence:
            case AsmOp::Barrier: a_.ins(dmb_ish()); break;
            case AsmOp::FrameAddr: a_.ins(mov_sp(X0, FP)); break;
            case AsmOp::ThreadPtr: target_os_macos ? thread_ptr(X0, S1) : a_.ins(mrs_tpidr(X0)); break;
            case AsmOp::ReturnAddr:
                a_.ins(ldst_uimm(3, 1, false, X0, FP, 8));
                if (pac_ret_ && record_) {
                    a_.ins(mov_reg(1, S1, LR));
                    a_.ins(mov_reg(1, LR, X0));
                    a_.ins(xpaclri());
                    a_.ins(mov_reg(1, X0, LR));
                    a_.ins(mov_reg(1, LR, S1));
                }
                break;
            case AsmOp::AtomicLoad: a_.ins(plain ? ldst_uimm(size, 1, false, X0, 1, 0) : ldar(size, X0, 1)); break;
            case AsmOp::AtomicStore: a_.ins(plain ? ldst_uimm(size, 0, false, 2, 1, 0) : stlr(size, 2, 1)); break;
            case AsmOp::AtomicXchg: a_.ins(swpal(size, 2, X0, 1)); break;
            case AsmOp::AtomicXadd: a_.ins(ldopal(LdOp::Add, size, 2, X0, 1)); break;
            case AsmOp::AtomicCas: a_.ins(casal(size, X0, 2, 1)); break;
            case AsmOp::AtomicAnd:
                a_.ins(mvn(1, T0, 2));
                a_.ins(ldopal(LdOp::Clr, size, T0, X0, 1));
                break;
            case AsmOp::AtomicOr: a_.ins(ldopal(LdOp::Set, size, 2, X0, 1)); break;
            case AsmOp::AtomicXor: a_.ins(ldopal(LdOp::Eor, size, 2, X0, 1)); break;
            case AsmOp::AtomicNand: {
                usize loop = a_.pos();
                a_.ins(ldaxr(size, X0, 1));
                a_.ins(logic_reg(Logic::And, 1, T0, X0, 2));
                a_.ins(mvn(1, T0, T0));
                a_.ins(stlxr(size, T1, T0, 1));
                a_.ins(cbnz(0, T1, i64(loop) - i64(a_.pos())));
                a_.ins(dmb_ish());
                break;
            }
            case AsmOp::AtomicCas16:
                a_.ins(ldstp(true, false, 2, 4, 5, 2, 0));
                a_.ins(ldstp(true, false, 2, 6, 7, 3, 0));
                a_.ins(mov_reg(1, T0, 4));
                a_.ins(mov_reg(1, T1, 5));
                a_.ins(caspal(4, 6, 1));
                a_.ins(logic_reg(Logic::Eor, 1, T0, T0, 4));
                a_.ins(logic_reg(Logic::Eor, 1, T1, T1, 5));
                a_.ins(logic_reg(Logic::Orr, 1, T0, T0, T1));
                a_.ins(ldstp(false, false, 2, 4, 5, 2, 0));
                a_.ins(cmp_imm(1, T0, 0));
                a_.ins(cset(0, X0, EQ));
                break;
            case AsmOp::Fenv:
                if ((arg & 7) > 3) fatal("a64: unsupported fenv operation %d in %s", int(arg & 7), codegen_fn);
                if (arg & 1) {
                    a_.ins(ldst_uimm(2, 1, false, T0, 1, 0));
                    a_.ins(arg & 2 ? msr_fpcr(T0) : msr_fpsr(T0));
                } else {
                    a_.ins(arg & 2 ? mrs_fpcr(T0) : mrs_fpsr(T0));
                    a_.ins(ldst_uimm(2, 0, false, T0, 1, 0));
                }
                a_.ins(movz(1, X0, 0));
                break;
            default:
                fatal("a64: unsupported asm operation %d in %s", int(k), codegen_fn);
        }
        asm_result(i);
    }
    void asm_result(Inst* i) {
        if (i->ty == Ty::None || !live(i)) return;
        if (is_fp(i->ty)) a_.ins(fmov_from_gpr(1, 0, X0));
        if (i->ty == Ty::I32 && asm_kind(i) == AsmOp::Syscall) a_.ins(mov_reg(0, X0, X0));
        move(loc_[i->id], is_fp(i->ty) ? V : 0, i);
    }

    const Inst* flags_of_ = nullptr;
    Cond flags_cc_ = AL;
    usize flags_at_ = SIZE_MAX;
    void select(Inst* i) {
        Inst* c = i->ops[0];
        bool reuse = skip_[c->id] == Fold::Fused && c == flags_of_ && a_.pos() == flags_at_;
        Cond cc = reuse ? flags_cc_ : condition(c);
        select_on(i, cc);
        flags_of_ = c, flags_cc_ = cc, flags_at_ = a_.pos();
    }
    void select_on(Inst* i, Cond cc) {
        if (is_fp(i->ty)) {
            u32 d = D(i, FS0);
            u32 x = F(i->ops[1], FS1);
            a_.ins(fcsel(dbl_of(i->ty), d, x, F(i->ops[2], FS2), cc));
            return done(i, d);
        }
        u32 d = D(i, S0);
        Inst* x = i->ops[1];
        Inst* y = i->ops[2];
        if (skip_[x->id] == Fold::Operand && skip_[y->id] == Fold::Operand) {
            u32 sf = sf_of(i->ty), ra = R(x->ops[0], S1), rb = R(x->ops[1], S2);
            a_.ins(csneg(sf, S2, rb, rb, cc));
            a_.ins(x->op == Op::Add ? add_reg(sf, d, ra, S2) : sub_reg(sf, d, ra, S2));
            return done(i, d);
        }
        auto next = [](const Inst* a, const Inst* b) { return u64(a->imm) == u64(b->imm) + 1; };
        if (x->op == Op::Const && y->op == Op::Const && (next(x, y) || next(y, x))) {
            bool up = next(x, y);
            u32 r = R(up ? y : x, S1);
            a_.ins(csinc(sf_of(i->ty), d, r, r, up ? invert(cc) : cc));
            return done(i, d);
        }
        u32 rx = R(x, S1);
        a_.ins(csel(1, d, rx, R(y, S2), cc));
        done(i, d);
    }

    void inst(Inst* i) {
        if (i == paired_ || post_[i->id]) return;
        if (is_vec_ty(i->ty) && i->op != Op::Load && i->op != Op::Phi) {
            if (live(i)) vector(i);
            return;
        }
        if (is_compare(i->op) || chain_[i->id]) {
            if (!live(i)) return;
            Cond cc = compare(i);
            u32 d = D(i, S0);
            a_.ins(cset(0, d, cc));
            return done(i, d);
        }
        switch (i->op) {
            case Op::Arg:
            case Op::Phi: return;
            case Op::Alloca:
            case Op::Const:
            case Op::FConst:
            case Op::GlobalAddr:
            case Op::StrAddr: return value(i);
            case Op::Add:  case Op::Sub:  case Op::Mul:   case Op::SDiv:
            case Op::UDiv: case Op::SRem: case Op::URem:  case Op::And:
            case Op::Or:   case Op::Xor:  case Op::Shl:   case Op::Shr:
            case Op::Sar:  case Op::Rotl: case Op::MulHS: case Op::MulHU:
                if (live(i)) int_binary(i);
                return;
            case Op::Load:
                if (live(i) && !pair(i)) load(i);
                return;
            case Op::Store:
                if (!pair(i)) store(i);
                return;
            case Op::Call: call(i); return;
            case Op::Syscall:
                save_before_call(i);
                asm_op(i);
                return restore_after_call(i);
            case Op::MemCopy:
                if (calls(i)) save_before_call(i);
                mem_copy(i);
                if (calls(i)) restore_after_call(i);
                return;
            case Op::Select:
                if (live(i)) select(i);
                return;
            case Op::Br:
                if (!pre_loads_.empty()) load_promoted(pre_loads_[i->block->id]);
                edge_moves(i->block, i->block->succs[0], true);
                if (wrap_ && framed_ && restore_at_[i->block->id]) epilogue(false);
                return jump(i->block, i->block->succs[0]);
            case Op::CallHi: return;
            case Op::CondBr: return cond_branch(i);
            case Op::Switch: return jump_table(i);
            case Op::Ret:
                if (i == tail_ret_) return;
                if (i->ops.size() == 2) {
                    Vec<PMove> moves = {{result_reg(i->ops[0], nullptr), loc_of(i->ops[0]), i->ops[0]},
                                        {result_reg(i->ops[0], i->ops[1]), loc_of(i->ops[1]), i->ops[1]}};
                    parallel(moves);
                } else if (!i->ops.empty()) {
                    move(result_reg(i->ops[0], nullptr), loc_of(i->ops[0]), i->ops[0]);
                }
                return epilogue();
            case Op::Unreachable: a_.ins(brk0()); return;
            case Op::VMem:
                if (is_prefetch(i)) {
                    static constexpr u32 level[] = {1, 4, 2, 0};
                    return a_.ins(prfm((i->imm & 4) << 2 | level[i->imm & 3], Rn(i->ops[0], S0)));
                }
                break;
            case Op::VToInt:
                if (live(i)) vtoint(i);
                return;
            default:
                if (live(i)) unary(i);
                return;
        }
        fatal("internal: a64: cannot generate code for '{}' (in {})", op_name(i->op), codegen_fn);
    }
    void vtoint(Inst* i) {
        u64 kind = u64(i->imm) & 15;
        u32 v = F(i->ops[0], FS0);
        if (kind == u64(VToIntKind::LowF32) || kind == u64(VToIntKind::LowF64)) {
            u32 d = D(i, FS0);
            if (v != d) a_.ins(fp_unary(FpUnary::Mov, kind == u64(VToIntKind::LowF64), d, v));
            return done(i, d);
        }
        u32 d = D(i, S0);
        if (kind == u64(VToIntKind::Low64)) a_.ins(fmov_to_gpr(1, d, v));
        else if (kind == u64(VToIntKind::Low32)) a_.ins(fmov_to_gpr(0, d, v));
        else if (kind == u64(VToIntKind::Extract)) {
            u32 lane = u32(u64(i->imm) >> 8 & 255), bytes = u32(u64(i->imm) >> 16 & 15);
            a_.ins(vumov(bytes, lane, d, v));
        } else {
            fatal("internal: a64: unsupported VToInt kind %llu in %s", static_cast<unsigned long long>(kind), codegen_fn);
        }
        done(i, d);
    }
    void vector(Inst* i) {
        static constexpr VOp3 ops[] = {VOp3::FAdd, VOp3::FSub, VOp3::FMul, VOp3::FDiv};
        bool f32 = i->ty == Ty::V128 && i->mem == Ty::F32, lanes = f32 || i->ty == Ty::V2F64;
        u32 d = D(i, FS0), dbl = !f32;
        Inst* x = i->ops.empty() ? nullptr : i->ops[0];
        if (i->op == Op::VOp) {
            u32 w = u32(i->imm), flags = u32(u64(i->imm) >> 32);
            if (flags & 1) {
                u32 ra = F(x, FS0);
                a_.ins(w | ra << 5 | d);
            } else if (flags & 2) {
                u32 rc = F(i->ops[0], FS0), ra = F(i->ops[1], FS1), rb = F(i->ops[2], FS2);
                u32 dst = (d == ra || d == rb) ? FS0 : d;
                if (dst != rc) a_.ins(vmov(dst, rc));
                a_.ins(w | rb << 16 | ra << 5 | dst);
                if (dst != d) a_.ins(vmov(d, dst));
            } else {
                u32 ra = F(x, FS0), rb = F(i->ops[1], FS1);
                a_.ins(w | rb << 16 | ra << 5 | d);
            }
        } else if (i->op == Op::Splat && x->is_const(0)) {
            a_.ins(vmovi_zero(d));
        } else if (i->op == Op::VConst && ty_size(i->ty) == 16) {
            u64 half[2];
            std::memcpy(half, vconst_bytes(mod_, f_, i), 16);
            a_.mov_imm(1, S0, half[0]);
            a_.mov_imm(1, S1, half[1]);
            a_.ins(fmov_from_gpr(1, d, S0));
            a_.ins(vins_d1(d, S1));
        } else if (i->op == Op::Splat && (lanes || is_fp(x->ty))) {
            u32 f_dbl = (i->ty == Ty::V2F64 || i->mem == Ty::F64 || x->ty == Ty::F64) ? 1 : 0;
            u32 r = F(x, FS1);
            if (i->imm == 0) a_.ins(vdup_lane0(f_dbl, d, r));
            else a_.ins(fp_unary(FpUnary::Mov, f_dbl, d, r));
        } else if (i->op == Op::Splat) {
            u32 sz = i->mem == Ty::I8 ? 0 : i->mem == Ty::I16 ? 1 : i->mem == Ty::I32 ? 2 : 3;
            u32 rx = R(x, S0);
            if (i->imm == 0) a_.ins(vdup_q_gpr(sz, d, rx));
            else a_.ins(fmov_from_gpr(sz == 3 ? 1 : 0, d, rx));
        } else if (i->op == Op::Copy || i->op == Op::Bitcast) {
            if (u32 r = F(x, FS0); r != d) a_.ins(vmov(d, r));
        } else if (lanes && i->op >= Op::FAdd && i->op <= Op::FDiv) {
            u32 a = F(x, FS0), b = F(i->ops[1], FS1);
            a_.ins(vop3(ops[int(i->op) - int(Op::FAdd)], dbl, d, a, b));
        } else if (lanes && i->op == Op::FFma) {
            u32 ra = F(i->ops[0], FS1), rb = F(i->ops[1], FS2), rc = F(i->ops[2], FS0);
            u32 dst = (d == ra || d == rb) ? FS0 : d;
            if (dst != rc) a_.ins(vmov(dst, rc));
            a_.ins(vop3(VOp3::FMla, dbl, dst, ra, rb));
            if (dst != d) a_.ins(vmov(d, dst));
        } else if (lanes && i->op == Op::FSqrt) {
            a_.ins(vfsqrt(dbl, d, F(x, FS0)));
        } else if (lanes && i->op == Op::FAbs) {
            a_.ins(vfabs(dbl, d, F(x, FS0)));
        } else if (lanes && i->op == Op::FNeg) {
            a_.ins(vfneg(dbl, d, F(x, FS0)));
        } else if (lanes && (i->op == Op::FMin || i->op == Op::FMax)) {
            u32 a = F(x, FS0), b = F(i->ops[1], FS1);
            a_.ins(vop3(i->op == Op::FMax ? VOp3::FMax : VOp3::FMin, dbl, d, a, b));
        } else if (i->op == Op::And || i->op == Op::Or || i->op == Op::Xor) {
            u32 a = F(x, FS0), b = F(i->ops[1], FS1);
            VOp3 op = i->op == Op::And ? VOp3::And : i->op == Op::Or ? VOp3::Orr : VOp3::Eor;
            a_.ins(vop3(op, 0, d, a, b));
        } else if (i->op == Op::Add || i->op == Op::Sub || i->op == Op::Mul) {
            u32 sz = i->mem == Ty::I8 ? 0 : i->mem == Ty::I16 ? 1 : i->mem == Ty::I32 ? 2 : 3;
            u32 a = F(x, FS0), b = F(i->ops[1], FS1);
            if (i->op == Op::Add) a_.ins(vadd_i(sz, d, a, b));
            else if (i->op == Op::Sub) a_.ins(vsub_i(sz, d, a, b));
            else if (sz < 3) a_.ins(vmul_i(sz, d, a, b));
            else fatal("internal: a64: 64-bit integer vector multiply has no NEON form in {}", codegen_fn);
        } else {
            fatal("internal: a64: vector operation '{}' in {}: no NEON form (ir/passes.h target_vector_op)",
                  op_name(i->op), codegen_fn);
        }
        done(i, d);
    }
    void value(Inst* i) {
        if (skip_[i->id] != Fold::None || !live(i)) return;
        if (i->op == Op::FConst) {
            u32 d = D(i, FS0);
            u64 bits = fp_bits(i->fimm, i->ty == Ty::F32);
            if (i32 k = fp_imm8(bits, i->ty != Ty::F32); k >= 0) {
                a_.ins(fmov_imm(i->ty != Ty::F32, d, u32(k)));
            } else {
                if (bits) remat(i, S1);
                a_.ins(fmov_from_gpr(1, d, bits ? S1 : ZR));
            }
            return done(i, d);
        }
        u32 d = D(i, S0);
        remat(i, d);
        done(i, d);
    }
    void unary(Inst* i) {
        Inst* x = i->ops.empty() ? nullptr : i->ops[0];
        u32 sf = sf_of(i->ty);
        switch (i->op) {
            case Op::Bswap:
            case Op::Clz:
            case Op::Ctz:
            case Op::Neg:
            case Op::Not: {
                if (i->op == Op::Neg && skip_[x->id] == Fold::Operand && x->op == Op::And) return bit_mask(i, x);
                u32 d = D(i, S0), r = R(x, S0);
                switch (i->op) {
                    case Op::Bswap: a_.ins(rev(sf, d, r)); break;
                    case Op::Clz: a_.ins(clz(sf, d, r)); break;
                    case Op::Ctz:
                        a_.ins(rbit(sf, d, r));
                        a_.ins(clz(sf, d, d));
                        break;
                    case Op::Neg: a_.ins(sub_reg(sf, d, ZR, r)); break;
                    default: a_.ins(mvn(sf, d, r)); break;
                }
                return done(i, d);
            }
            case Op::Popcnt: {
                u32 r = R(x, S0), d = D(i, S0);
                if (x->ty != Ty::I64) a_.ins(mov_reg(0, S0, r)), r = S0;
                a_.ins(fmov_from_gpr(1, FS0, r));
                a_.ins(cnt8b(FS0, FS0));
                a_.ins(addv8b(FS0, FS0));
                a_.ins(fmov_to_gpr(0, d, FS0));
                return done(i, d);
            }
            case Op::FAdd:
            case Op::FSub:
            case Op::FMul:
            case Op::FDiv: {
                u32 d = D(i, FS0), a = F(x, FS0), b = F(i->ops[1], FS1);
                FBin op = i->op == Op::FAdd ? FBin::Add : i->op == Op::FSub ? FBin::Sub : i->op == Op::FMul ? FBin::Mul : FBin::Div;
                a_.ins(fbin(op, dbl_of(i->ty), d, a, b));
                return done(i, d);
            }
            case Op::FMin:
            case Op::FMax: {
                u32 d = D(i, FS0), a = F(x, FS0), b = F(i->ops[1], FS1);
                a_.ins(fcmpe(dbl_of(i->ty), a, b));
                a_.ins(fcsel(dbl_of(i->ty), d, a, b, i->op == Op::FMin ? MI : GT));
                return done(i, d);
            }
            case Op::FFma: {
                u32 a = F(x, FS0), b = F(i->ops[1], FS1), c = F(i->ops[2], FS2), d = D(i, FS0);
                a_.ins(fmadd(dbl_of(i->ty), d, a, b, c));
                return done(i, d);
            }
            case Op::FNeg:
            case Op::FSqrt:
            case Op::FAbs:
            case Op::FRound: {
                FpUnary op = FpUnary::Neg;
                if (i->op == Op::FSqrt) op = FpUnary::Sqrt;
                else if (i->op == Op::FAbs) op = FpUnary::Abs;
                else if (i->op == Op::FRound) {
                    static constexpr FpUnary modes[] = {FpUnary::RintN, FpUnary::RintM, FpUnary::RintP,
                                                        FpUnary::RintZ};
                    if (i->imm & 4) op = (i->imm & 8) ? FpUnary::RintI : FpUnary::RintX;
                    else op = modes[i->imm & 3];
                }
                u32 d = D(i, FS0);
                a_.ins(fp_unary(op, dbl_of(i->ty), d, F(x, FS0)));
                return done(i, d);
            }
            case Op::FCopySign: {
                u32 s = dbl_of(i->ty), top = s ? 63 : 31;
                a_.ins(fmov_to_gpr(1, S0, F(x, FS0)));
                a_.ins(fmov_to_gpr(1, S1, F(i->ops[1], FS1)));
                a_.ins(lsl_imm(s, S0, S0, 1));
                a_.ins(lsr_imm(s, S0, S0, 1));
                a_.ins(lsr_imm(s, S1, S1, top));
                a_.ins(logic_reg(Logic::Orr, s, S0, S0, S1, false, 0, top));
                u32 d = D(i, FS0);
                a_.ins(fmov_from_gpr(s, d, S0));
                return done(i, d);
            }
            case Op::SExt: {
                u32 d = D(i, S0);
                a_.ins(sxtw(d, R(x, S0)));
                return done(i, d);
            }
            case Op::ZExt: {
                u32 d = D(i, S0), r = R(x, S0);
                if (d != r) a_.ins(mov_reg(1, d, r));
                return done(i, d);
            }
            case Op::Trunc: {
                u32 d = D(i, S0);
                a_.ins(mov_reg(0, d, R(x, S0)));
                return done(i, d);
            }
            case Op::SExt8:
            case Op::SExt16:
            case Op::ZExt8:
            case Op::ZExt16: {
                u32 d = D(i, S0), r = R(x, S0);
                if (i->op == Op::SExt8) a_.ins(sxtb(sf, d, r));
                else if (i->op == Op::SExt16) a_.ins(sxth(sf, d, r));
                else if (i->op == Op::ZExt8) a_.ins(uxtb(d, r));
                else a_.ins(uxth(d, r));
                return done(i, d);
            }
            case Op::SIToF:
            case Op::UIToF: {
                u32 d = D(i, FS0), r = R(x, S0);
                if (i->op == Op::SIToF) a_.ins(scvtf(sf_of(x->ty), dbl_of(i->ty), d, r));
                else a_.ins(ucvtf(sf_of(x->ty), dbl_of(i->ty), d, r));
                return done(i, d);
            }
            case Op::FToSI: {
                u32 r = F(x, FS0), d = D(i, S0), dbl = dbl_of(x->ty);
                a_.ins(fcvtzs(sf, dbl, d, r));
                u64 limit = dbl ? (sf ? 0x43E0000000000000ULL : 0x41E0000000000000ULL) : (sf ? 0x5F000000ULL : 0x4F000000ULL);
                a_.mov_imm(1, S1, limit);
                a_.ins(fmov_from_gpr(dbl, FS1, S1));
                a_.ins(fcmp(dbl, r, FS1));
                a_.mov_imm(sf, S1, sf ? u64{1} << 63 : u64{1} << 31);
                a_.ins(csel(sf, d, d, S1, MI));
                return done(i, d);
            }
            case Op::FExt:
            case Op::FTrunc:
            case Op::FRound32: {
                u32 d = D(i, FS0), r = F(x, FS0);
                if (i->op == Op::FExt) a_.ins(x->ty == Ty::F32 ? fcvt_d_s(d, r) : fp_unary(FpUnary::Mov, 1, d, r));
                else if (i->op == Op::FTrunc)
                    a_.ins(x->ty == Ty::F64 ? fcvt_s_d(d, r) : fp_unary(FpUnary::Mov, 1, d, r));
                else a_.ins(fcvt_s_d(d, r)), a_.ins(fcvt_d_s(d, d));
                return done(i, d);
            }
            case Op::Bitcast:
            case Op::Copy:
                if (is_fp(i->ty)) {
                    u32 d = D(i, FS0);
                    if (!is_fp(x->ty)) a_.ins(fmov_from_gpr(1, d, R(x, S0)));
                    else if (u32 r = F(x, FS0); d != r) a_.ins(fp_unary(FpUnary::Mov, 1, d, r));
                    return done(i, d);
                } else {
                    u32 d = D(i, S0);
                    if (i32 l = loc_of(x); l >= V) a_.ins(fmov_to_gpr(1, d, u32(l - V)));
                    else if (u32 r = R(x, S0); d != r) a_.ins(mov_reg(1, d, r));
                    return done(i, d);
                }
            default: fatal("internal: a64: cannot generate code for '{}' (in {})", op_name(i->op), codegen_fn);
        }
    }

    void entry_moves() {
        Vec<Inst*> args(f_.params.size(), nullptr);
        for (Inst* i : f_.blocks[0]->insts)
            if (i->op == Op::Arg && !i->dead && usize(i->imm) < args.size() && live(i)) args[i->imm] = i;
        Vec<PMove> moves;
        Vec<Pair<Inst*, i32>> stack;
        u32 n[3] = {};
        for (usize k = 0; k < f_.params.size(); ++k) {
            bool fp = is_fp(f_.params[k]);
            i32 r = next_arg(fp, n);
            if (!args[k]) continue;
            if (r >= 0) moves.push_back({loc_[args[k]->id], fp ? V + r : r, args[k]});
            else stack.push_back({args[k], -1 - r});
        }
        parallel(moves);
        for (auto [arg, k] : stack) {
            i32 l = loc_[arg->id];
            u32 r = l >= V ? u32(l - V) : l >= 0 ? u32(l) : S0;
            mem_access(3, 1, l >= V, r, FP, i64(upper_) + 8 * k);
            if (l < 0) mem_access(3, 0, false, S0, SP, slot_off(l));
        }
    }

    template <class F>
    void for_each_child(const Block* b, F&& fn) {
        if (!any_split_) return;
        for (i32 sl : block_regions_[b->id])
            for (auto& [v, c] : region_children_[sl]) fn(usize(v), loc_[c]);
    }
    void load_promoted(const Vec<Pair<i32, i8>>& loads) {
        for (auto& [v, r] : loads) move(r, home_loc_[v], inst_of_[v]);
    }
    void store_def_slot(const Inst* i) {
        if (i32 s = def_slot_[i->id], l = loc_[i->id]; s != no_loc && l >= 0) move(s, l, i);
    }
    void segments_before(const Inst* i) {
        for (const SegEvent& e : seg_at_[i->id]) {
            if (e.kind == SegEvent::End) continue;
            usize v = usize(e.v);
            slot_of_[v] = loc_[v];
            if (e.kind == SegEvent::Load || i->op == Op::CallHi) move(e.reg, slot_of_[v], inst_of_[v]);
            loc_[v] = e.reg;
        }
    }
    void segments_after(const Inst* i) {
        for (const SegEvent& e : seg_at_[i->id])
            if (usize v = usize(e.v); e.kind == SegEvent::Def) {
                if (i->op != Op::CallHi) move(home_loc_[v], e.reg, inst_of_[v]);
            } else if (e.kind == SegEvent::End) loc_[v] = slot_of_[v];
    }

    void emit() {
        if (bti_) a_.ins(bti_c());
        if (!wrap_) prologue();
        entry_moves();
        find_forwarders();
        if (bti_) {
            jt_target_.assign(f_.blocks.size(), 0);
            for (const Block* b : f_.blocks)
                if (const Inst* t = b->terminator(); t && t->op == Op::Switch) {
                    JumpTargets jt = jump_targets(f_, t);
                    for (Block* x : jt.targets) jt_target_[fwd_[x->id]->id] = 1;
                }
        }
        usize count = 0;
        for (const Block* b : f_.blocks) count += b->insts.size();
        small_ = count <= 3072;
        block_pos_.assign(f_.blocks.size(), 0);
        for (Block* b : f_.blocks) {
            if (forwards(b)) continue;
            block_pos_[b->id] = a_.pos();
            if (bti_ && jt_target_[b->id]) a_.ins(bti_jc());
            if (wrap_) {
                framed_ = framed_blocks_[b->id];
                if (wrap_roots_[b->id]) prologue();
                if (!framed_ && restore_at_[b->id]) framed_ = true, epilogue(false), framed_ = false;
            }
            for_each_child(b, [&](usize v, i32 l) {
                loc_[v] = l;
                if (remat_[v]) skip_[v] = l < 0 ? Fold::Remat : Fold::None;
            });
            if (moves_at_entry(b)) edge_moves(b->preds[0], b, false);
            if (!block_segs_.empty())
                for (auto& [v, r] : block_segs_[b->id]) loop_slot_[v] = loc_[v], loc_[v] = r;
            if (!entry_loads_.empty()) load_promoted(entry_loads_[b->id]);
            if (any_def_slot_)
                for (const Inst* i : b->insts)
                    if (i->op == Op::Arg || i->op == Op::Phi) store_def_slot(i);
            for (at_ = 0; at_ < b->insts.size(); ++at_) {
                Inst* i = b->insts[at_];
                if (i->dead) continue;
                bool segs = !seg_at_.empty() && !seg_at_[i->id].empty();
                if (segs) segments_before(i);
                inst(i);
                if (any_def_slot_ && i->op != Op::Arg && i->op != Op::Phi) store_def_slot(i);
                if (segs) segments_after(i);
            }
            if (!block_segs_.empty())
                for (auto& [v, r] : block_segs_[b->id]) loc_[v] = loop_slot_[v];
            for_each_child(b, [&](usize v, i32) {
                loc_[v] = split_home_[v];
                if (remat_[v]) skip_[v] = remat_[v] == RematValue ? Fold::Remat : Fold::None;
            });
        }
        for (const Fix& x : fixes_) {
            i64 off = i64(block_pos_[x.block]) - i64(x.at);
            if (x.bits == 32) a_.set(x.at, u32(block_pos_[x.block] - x.word));
            else if (x.bits == 26) a_.set(x.at, x.word | b(off));
            else if (off >= -(i64{2} << x.bits) && off < (i64{2} << x.bits)) a_.set(x.at, x.word | (u32(off >> 2) & ((1u << x.bits) - 1)) << 5);
            else out_of_range = true;
        }
    }
};

void emit_call(FuncCode& out, Function* g) {
    if (!g) {
        out.a.ins(brk0());
        return;
    }
    out.calls.push_back({u32(out.a.pos()), g});
    out.a.ins(bl(0));
}

void emit_setjmp_body(A64Asm& a) {
    for (u32 k = 0; k < 10; k += 2) a.ins(ldstp(false, false, 2, 19 + k, 20 + k, 0, i32(8 * k)));
    a.ins(ldstp(false, false, 2, FP, LR, 0, 80));
    a.ins(mov_sp(T0, SP));
    a.ins(ldst_uimm(3, 0, false, T0, 0, 96));
    for (u32 k = 0; k < 8; k += 2) a.ins(ldstp(false, true, 2, 8 + k, 9 + k, 0, i32(104 + 8 * k)));
    a.ins(movz(0, X0, 0));
    a.ins(ret());
}

struct FwdBranch {
    A64Asm* a = nullptr;
    usize at = 0;
    u32 word = 0;
    bool narrow = false;
    void bind() const {
        i64 off = i64(a->pos()) - i64(at);
        a->set(at, word | (u32(off >> 2) & (narrow ? 0x3FFFu : 0x7FFFFu)) << 5);
    }
};
FwdBranch fwd_branch(A64Asm& a, u32 word, bool narrow = false) {
    usize at = a.pos();
    a.ins(word);
    return {&a, at, word, narrow};
}
void loop_while_above_64(A64Asm& a, usize loop) {
    a.ins(subs_imm(1, 2, 2, 64));
    a.ins(b_cond(HI, i64(loop) - i64(a.pos())));
}

void emit_block_copy(A64Asm& a, bool overlap) {
    auto ld = [&](u32 q, u32 base, i32 off) { a.ins(ldstp_q(true, 2, q, q + 1, base, off)); };
    auto st = [&](u32 q, u32 base, i32 off) { a.ins(ldstp_q(false, 2, q, q + 1, base, off)); };
    auto ends = [&](u32 size) {
        bool fp = size == 4;
        u32 r = fp ? 16 : 4;
        a.ins(sub_imm(1, 3, 2, 1u << size));
        a.ins(ldst_uimm(size, 1, fp, r, 1, 0));
        a.ins(ldst_reg(size, 1, fp, r + 1, 1, 3));
        a.ins(ldst_uimm(size, 0, fp, r, 0, 0));
        a.ins(ldst_reg(size, 0, fp, r + 1, 0, 3));
        a.ins(ret());
    };
    a.ins(cmp_imm(1, 2, 16));
    FwdBranch to16 = fwd_branch(a, b_cond(HS, 0));
    FwdBranch to8 = fwd_branch(a, tbnz(2, 3, 0), true);
    FwdBranch to4 = fwd_branch(a, tbnz(2, 2, 0), true);
    FwdBranch none = fwd_branch(a, cbz(1, 2, 0));
    a.ins(ldst_uimm(0, 1, false, 4, 1, 0));
    FwdBranch one = fwd_branch(a, tbz(2, 1, 0), true);
    a.ins(sub_imm(1, 3, 2, 2));
    a.ins(ldst_reg(1, 1, false, 5, 1, 3));
    a.ins(ldst_reg(1, 0, false, 5, 0, 3));
    one.bind();
    a.ins(ldst_uimm(0, 0, false, 4, 0, 0));
    none.bind();
    a.ins(ret());
    to4.bind();
    ends(2);
    to8.bind();
    ends(3);
    to16.bind();
    a.ins(cmp_imm(1, 2, 32));
    FwdBranch to32 = fwd_branch(a, b_cond(HI, 0));
    ends(4);

    to32.bind();
    a.ins(add_reg(1, 4, 1, 2));
    a.ins(add_reg(1, 5, 0, 2));
    a.ins(cmp_imm(1, 2, 128));
    FwdBranch to_long = fwd_branch(a, b_cond(HI, 0));
    ld(16, 1, 0);
    ld(18, 4, -32);
    a.ins(cmp_imm(1, 2, 64));
    FwdBranch two = fwd_branch(a, b_cond(LS, 0));
    ld(20, 1, 32);
    ld(22, 4, -64);
    st(20, 0, 32);
    st(22, 5, -64);
    two.bind();
    st(16, 0, 0);
    st(18, 5, -32);
    a.ins(ret());

    to_long.bind();
    u32 low4 = u32(bitmask_imm(15, 1));
    FwdBranch back;
    if (overlap) {
        a.ins(sub_reg(1, 3, 0, 1));
        a.ins(cmp_reg(1, 3, 2));
        back = fwd_branch(a, b_cond(LO, 0));
    }
    a.ins(ldst_uimm(4, 1, true, 24, 1, 0));
    a.ins(logic_imm(Logic::And, 1, 3, 0, low4));
    a.ins(sub_reg(1, 1, 1, 3));
    a.ins(add_reg(1, 2, 2, 3));
    ld(20, 1, 16);
    a.ins(ldstp_q(true, 3, 22, 23, 1, 48));
    a.ins(sub_reg(1, 3, 0, 3));
    a.ins(ldst_uimm(4, 0, true, 24, 0, 0));
    a.ins(sub_imm(1, 3, 3, 16));
    a.ins(subs_imm(1, 2, 2, 144));
    FwdBranch tail = fwd_branch(a, b_cond(LS, 0));
    usize loop = a.pos();
    st(20, 3, 32);
    ld(20, 1, 32);
    a.ins(ldstp_q(false, 3, 22, 23, 3, 64));
    a.ins(ldstp_q(true, 3, 22, 23, 1, 64));
    loop_while_above_64(a, loop);
    tail.bind();
    ld(16, 4, -64);
    ld(18, 4, -32);
    st(20, 3, 32);
    st(22, 3, 64);
    st(16, 5, -64);
    st(18, 5, -32);
    a.ins(ret());
    if (!overlap) return;

    back.bind();
    a.ins(ldst_unscaled(4, 1, true, 24, 4, -16));
    a.ins(logic_imm(Logic::And, 1, 3, 5, low4));
    a.ins(sub_reg(1, 4, 4, 3));
    a.ins(sub_reg(1, 2, 2, 3));
    ld(20, 4, -32);
    a.ins(ldstp_q(true, 3, 22, 23, 4, -64));
    a.ins(sub_reg(1, 3, 5, 3));
    a.ins(ldst_unscaled(4, 0, true, 24, 5, -16));
    a.ins(subs_imm(1, 2, 2, 128));
    FwdBranch head = fwd_branch(a, b_cond(LS, 0));
    loop = a.pos();
    st(20, 3, -32);
    ld(20, 4, -32);
    a.ins(ldstp_q(false, 3, 22, 23, 3, -64));
    a.ins(ldstp_q(true, 3, 22, 23, 4, -64));
    loop_while_above_64(a, loop);
    head.bind();
    ld(16, 1, 32);
    ld(18, 1, 0);
    st(20, 3, -32);
    st(22, 3, -64);
    st(16, 0, 32);
    st(18, 0, 0);
    a.ins(ret());
}

void emit_memset(A64Asm& a) {
    constexpr u32 v = 16;
    auto pair = [&](u32 base, i32 off) { a.ins(ldstp_q(false, 2, v, v, base, off)); };
    auto ends = [&](u32 size) {
        a.ins(sub_imm(1, 3, 2, 1u << size));
        a.ins(ldst_uimm(size, 0, true, v, 0, 0));
        a.ins(ldst_reg(size, 0, true, v, 0, 3));
        a.ins(ret());
    };
    a.ins(vdup_byte(v, 1));
    a.ins(cmp_imm(1, 2, 16));
    FwdBranch to16 = fwd_branch(a, b_cond(HS, 0));
    FwdBranch to8 = fwd_branch(a, tbnz(2, 3, 0), true);
    FwdBranch to4 = fwd_branch(a, tbnz(2, 2, 0), true);
    FwdBranch none = fwd_branch(a, cbz(1, 2, 0));
    a.ins(ldst_uimm(0, 0, false, 1, 0, 0));
    FwdBranch one = fwd_branch(a, tbz(2, 1, 0), true);
    a.ins(sub_imm(1, 3, 2, 2));
    a.ins(ldst_reg(1, 0, true, v, 0, 3));
    none.bind();
    one.bind();
    a.ins(ret());
    to4.bind();
    ends(2);
    to8.bind();
    ends(3);
    to16.bind();
    a.ins(cmp_imm(1, 2, 32));
    FwdBranch to32 = fwd_branch(a, b_cond(HI, 0));
    ends(4);
    to32.bind();
    a.ins(add_reg(1, 5, 0, 2));
    a.ins(cmp_imm(1, 2, 128));
    FwdBranch to_long = fwd_branch(a, b_cond(HI, 0));
    a.ins(cmp_imm(1, 2, 64));
    FwdBranch two = fwd_branch(a, b_cond(LS, 0));
    pair(0, 32);
    pair(5, -64);
    two.bind();
    pair(0, 0);
    pair(5, -32);
    a.ins(ret());
    to_long.bind();
    a.ins(ldst_uimm(4, 0, true, v, 0, 0));
    a.ins(logic_imm(Logic::And, 1, 3, 0, u32(bitmask_imm(15, 1))));
    a.ins(add_reg(1, 2, 2, 3));
    a.ins(sub_reg(1, 3, 0, 3));
    a.ins(sub_imm(1, 3, 3, 16));
    a.ins(sub_imm(1, 2, 2, 80));
    usize loop = a.pos();
    pair(3, 32);
    a.ins(ldstp_q(false, 3, v, v, 3, 64));
    loop_while_above_64(a, loop);
    pair(5, -64);
    pair(5, -32);
    a.ins(ret());
}

bool emit_handwritten(Function* f, const Module& m, FuncCode& out, bool bti) {
    if (!f->is_runtime || f->user_body) return false;
    A64Asm& a = out.a;
    const String& n = f->name;
    if (n == "setjmp") {
        if (bti) a.ins(bti_c());
        a.ins(ldst_uimm(3, 0, false, ZR, 0, 176));
        emit_setjmp_body(a);
        return true;
    }
    if (n == "sigsetjmp") {
        if (bti) a.ins(bti_c());
        a.ins(sxtw(T0, 1));
        a.ins(ldst_uimm(3, 0, false, T0, 0, 176));
        usize at = a.pos();
        a.ins(cbz(0, 1, 0));
        if constexpr (target_os_macos) {
            a.ins(ldstp(false, false, 3, X0, LR, SP, -16));
            emit_call(out, find_function(m, "__ftl_host_sigmask"));
            a.ins(ldstp(true, false, 1, X0, LR, SP, 16));
            a.set(at, cbz(0, 1, i64(a.pos()) - i64(at)));
            emit_setjmp_body(a);
            return true;
        }
        a.ins(mov_reg(1, T1, 0));
        a.ins(movz(1, 0, 0));
        a.ins(movz(1, 1, 0));
        a.ins(add_imm(1, 2, T1, 184));
        a.ins(movz(1, 3, 8));
        a.ins(movz(1, X8, 135));
        a.ins(svc0());
        a.ins(mov_reg(1, 0, T1));
        a.set(at, cbz(0, 1, i64(a.pos()) - i64(at)));
        emit_setjmp_body(a);
        return true;
    }
    if (n == "longjmp") {
        if (bti) a.ins(bti_c());
        for (u32 k = 0; k < 10; k += 2) a.ins(ldstp(true, false, 2, 19 + k, 20 + k, 0, i32(8 * k)));
        a.ins(ldstp(true, false, 2, FP, LR, 0, 80));
        a.ins(ldst_uimm(3, 1, false, T0, 0, 96));
        a.ins(mov_sp(SP, T0));
        for (u32 k = 0; k < 8; k += 2) a.ins(ldstp(true, true, 2, 8 + k, 9 + k, 0, i32(104 + 8 * k)));
        a.ins(cmp_imm(0, 1, 0));
        a.ins(csinc(0, X0, 1, ZR, NE));
        a.ins(ret());
        return true;
    }
    if (n == "__ftl_host_entry") {
        bool threads = find_function(m, "__ftl_clone") != nullptr;
        if (!find_function(m, "__ftl_host_signal")
            || (threads && (!find_function(m, "__ftl_host_thread") || !find_function(m, "__ftl_thread_main"))))
            fatal("internal: a64: the optimizer dropped a function __ftl_host_entry calls");
        if (bti) a.ins(bti_c());
        a.ins(cmp_imm(1, X0, 0));
        usize adr1 = a.pos();
        a.ins(adr(X0, 0));
        usize adr2 = a.pos();
        a.ins(adr(1, 0));
        a.ins(csel(1, X0, X0, 1, EQ));
        a.ins(ret());
        usize sig_ent = a.pos();
        if (bti) a.ins(bti_c());
        a.ins(ldstp(false, false, 3, FP, LR, SP, -16));
        a.ins(mov_sp(FP, SP));
        emit_call(out, find_function(m, "__ftl_host_signal"));
        a.ins(ldstp(true, false, 1, FP, LR, SP, 16));
        a.ins(ret());
        usize thr_ent = a.pos();
        if (bti) a.ins(bti_c());
        a.ins(ldstp(false, false, 3, FP, LR, SP, -16));
        a.ins(mov_sp(FP, SP));
        a.ins(mov_reg(1, 19, X0));
        emit_call(out, find_function(m, "__ftl_host_thread"));
        a.ins(mov_reg(1, X0, 19));
        emit_call(out, find_function(m, "__ftl_thread_main"));
        a.ins(brk0());
        a.set(adr1, adr(X0, i64(sig_ent) - i64(adr1)));
        a.set(adr2, adr(1, i64(thr_ent) - i64(adr2)));
        return true;
    }
    if (n == "__ftl_sig_tramp" && !target_os_macos) {
        if (bti) a.ins(bti_c());
        a.ins(mov_reg(1, T0, X0));
        usize adr_sig = a.pos();
        a.ins(adr(X0, 0));
        usize at = a.pos();
        a.ins(cbz(1, T0, 0));
        usize adr_ret = a.pos();
        a.ins(adr(X0, 0));
        a.set(at, cbz(1, T0, i64(a.pos()) - i64(at)));
        a.ins(ret());
        usize sig_ent = a.pos();
        if (bti) a.ins(bti_c());
        a.ins(ldstp(false, false, 3, FP, LR, SP, -16));
        a.ins(mov_sp(FP, SP));
        emit_call(out, find_function(m, "__ftl_sig_dispatch"));
        a.ins(ldstp(true, false, 1, FP, LR, SP, 16));
        a.ins(ret());
        usize ret_ent = a.pos();
        if (bti) a.ins(bti_c());
        a.ins(movz(1, X8, 139));
        a.ins(svc0());
        a.ins(brk0());
        a.set(adr_sig, adr(X0, i64(sig_ent) - i64(adr_sig)));
        a.set(adr_ret, adr(X0, i64(ret_ent) - i64(adr_ret)));
        return true;
    }
    if (f->params.size() == 3 && (n == "memcpy" || n == "memset" || n == "memmove")) {
        if (bti) a.ins(bti_c());
        if (n == "memset") emit_memset(a);
        else emit_block_copy(a, n == "memmove");
        return true;
    }
    if (n == "__ftl_vdso_call") {
        if (bti) a.ins(bti_c());
        a.ins(mov_reg(1, S1, 2));
        a.ins(br(S1));
        return true;
    }
    if (n == "__ftl_fnptr_raw") {
        if (bti) a.ins(bti_c());
        for (u32 w : {0xF140401Fu, 0x54000103u, 0xAA0003F0u, 0xAA0103E0u, 0xAA0203E1u, 0xAA0303E2u, 0xAA0403E3u,
                      0xAA0503E4u, 0xD61F0200u, 0xD2800000u, 0x2F00E400u, 0xD65F03C0u})
            a.ins(w);
        return true;
    }
    if (!target_os_macos && (n == "__ftl_clone" || n == "__ftl_spawn_clone")) {
        if (bti) a.ins(bti_c());
        a.ins(mov_reg(1, T0, 5));
        a.ins(mov_reg(1, T1, 3));
        a.ins(mov_reg(1, 3, 4));
        a.ins(mov_reg(1, 4, T1));
        a.ins(movz(1, X8, 220));
        a.ins(svc0());
        usize at = a.pos();
        a.ins(cbz(1, X0, 0));
        a.ins(ret());
        a.set(at, cbz(1, X0, i64(a.pos()) - i64(at)));
        a.ins(movz(1, FP, 0));
        a.ins(mov_reg(1, X0, T0));
        emit_call(out, find_function(m, n == "__ftl_clone" ? "__ftl_thread_main" : "__ftl_spawn_child"));
        a.ins(brk0());
        return true;
    }
    return false;
}

void generate(Function* f, const Module& m, FuncCode& out, const CodegenOptions& opts) {
    codegen_fn = f->name.c_str();
    if (emit_handwritten(f, m, out, opts.a64_bti)) return;
    if (f->naked_asm)
        for (const Inst* i : insts_of(*f))
            if (is_asm(i, AsmOp::NakedBlob)) {
                for (char c : m.strings[asm_arg(i)]) out.a.code.push_back(u8(c));
                return;
            }
    FuncGen g(*f, m, out, opts, false);
    g.run();
    if (!g.out_of_range) return;
    out.a.code.clear(), out.data.clear(), out.calls.clear();
    FuncGen(*f, m, out, opts, true).run();
}

}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__FTLC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
struct ExecutableState {
    FuncCode entry;
    i32 tcb = -1;
    i32 pie_relocs = -1;
    Vec<const Function*> memo_calls;
};
#if defined(__GNUC__) && !defined(__clang__) && !defined(__FTLC__)
#pragma GCC diagnostic pop
#endif

Executable::Executable(const CodegenOptions& opts) : opts_(opts), s_(new ExecutableState) {}
Executable::~Executable() { delete s_; }

void Executable::begin(IR::Module& m) {
    m_ = &m;
    A64Asm& a = s_->entry.a;
    Function* exit_fn = find_function(m, "__ftl_exit");
    s_->tcb = add_tcb_global(m);
    if (opts_.stack_protector) opts_.stack_chk_fail = find_function(m, "__stack_chk_fail");
    s_->memo_calls.clear();
    if (memo_on)
        for (const Function* g : m.funcs)
            if (g->is_runtime
                && (g->name == "memset" || g->name == "memmove" || g->name == "__ftl_sincosf2" || g->name == "__ftl_sincos2"
                    || g->name == "__ftl_fd_write"))
                s_->memo_calls.push_back(g);
    if constexpr (!target_os_macos) {
        if (opts_.pie) {
            IR::Global pr;
            pr.name = "__ftl_pie_relocs";
            pr.size = 32, pr.align = 8, pr.zero = false, pr.readonly = true;
            pr.data.assign(32, 0);
            m.globals.push_back(std::move(pr));
            s_->pie_relocs = i32(m.globals.size() - 1);
            // Zero-ld.so static-PIE self-relocator + RELRO mprotect:
            // x9 = runtime _start - entry_vaddr = load_bias.
            a.ins(adr(T0, 0));
            mov_addr(a, s_->entry.data, T1, s_->pie_relocs, false, false, true);
            a.ins(ldst_post(3, 1, false, 11, T1, 8));
            a.ins(sub_reg(1, T0, T0, 11));
            a.ins(ldst_post(3, 1, false, 13, T1, 8));
            a.ins(ldst_post(3, 1, false, 14, T1, 8));
            a.ins(ldst_post(3, 1, false, 11, T1, 8));
            FwdBranch reloc_done = fwd_branch(a, cbz(1, 11, 0));
            usize loop = a.pos();
            a.ins(ldst_post(3, 1, false, 12, T1, 8));
            a.ins(ldst_reg(3, 1, false, S0, T0, 12));
            a.ins(add_reg(1, S0, S0, T0));
            a.ins(ldst_reg(3, 0, false, S0, T0, 12));
            a.ins(subs_imm(1, 11, 11, 1));
            a.ins(b_cond(NE, i64(loop) - i64(a.pos())));
            reloc_done.bind();
            FwdBranch relro_done = fwd_branch(a, cbz(1, 14, 0));
            a.ins(add_reg(1, 0, T0, 13));
            a.ins(mov_reg(1, 1, 14));
            a.ins(movz(1, 2, 1));
            a.ins(movz(1, X8, 226));
            a.ins(svc0());
            relro_done.bind();
        }
    }
    if constexpr (target_os_macos) {
        for (u32 k = 0; k < 3; ++k) a.ins(mov_reg(1, 19 + k, k));
    } else {
        mov_addr(a, s_->entry.data, T0, s_->tcb, false, false, opts_.pie);
        a.ins(msr_tpidr(T0));
    }
    a.ins(movz(1, FP, 0));
    a.ins(movz(1, LR, 0));
    if constexpr (!target_os_macos) {
        constexpr StringView gate = "__ftl_cpu_gate";
        for (Function* f : m.funcs)
            if (f->name.size() == gate.size() && f->name == gate && !f->is_runtime) {
                a.ins(mov_sp(X0, SP));
                emit_call(s_->entry, f);
                break;
            }
    }
    if constexpr (!target_os_macos) {
        a.ins(ldst_uimm(3, 1, false, X0, SP, 0));
        a.ins(add_imm(1, 1, SP, 8));
        a.ins(add_reg(1, 2, 1, X0, 0, 3));
        a.ins(add_imm(1, 2, 2, 8));
    }
    for (usize g = 0; g < m.globals.size(); ++g)
        if (m.globals[g].name == "environ" || m.globals[g].name == "__ftl_envp") {
            mov_addr(a, s_->entry.data, T0, i32(g), false, false, opts_.pie);
            a.ins(ldst_uimm(3, 0, false, 2, T0, 0));
        }
    if constexpr (target_os_macos) {
        mov_addr(a, s_->entry.data, X0, s_->tcb, false, false, true);
        for (u32 k = 0; k < 2; ++k) a.ins(mov_reg(1, 1 + k, 19 + k));
        emit_call(s_->entry, find_function(m, String(target_start_hook).c_str()));
        if (opts_.stack_protector)
            if (Function* f = find_function(m, "__ftl_ssp_init")) emit_call(s_->entry, f);
        for (u32 k = 0; k < 3; ++k) a.ins(mov_reg(1, k, 19 + k));
    } else if (opts_.stack_protector) {
        if (Function* f = find_function(m, "__ftl_ssp_init")) emit_call(s_->entry, f);
        a.ins(ldst_uimm(3, 1, false, X0, SP, 0));
        a.ins(add_imm(1, 1, SP, 8));
        a.ins(add_reg(1, 2, 1, X0, 0, 3));
        a.ins(add_imm(1, 2, 2, 8));
    }
    emit_call(s_->entry, m.main);
    if (exit_fn) emit_call(s_->entry, exit_fn);
    a.ins(brk0());
}

namespace {

template <class T>
struct Ordinals {
    Vec<T> list;
    UnorderedMap<T, i32> at;
    static constexpr usize few = 16;
    [[nodiscard]] i32 find(T x) const {
        if (list.size() <= few) {
            for (usize k = 0; k < list.size(); ++k)
                if (list[k] == x) return i32(k);
            return -1;
        }
        auto it = at.find(x);
        return it == at.end() ? -1 : it->second;
    }
    i32 ordinal(T x) {
        i32 k = find(x);
        if (k >= 0) return k;
        list.push_back(x);
        if (list.size() == few + 1)
            for (usize j = 0; j < list.size(); ++j) at.emplace(list[j], i32(j));
        else if (list.size() > few + 1) at.emplace(x, i32(list.size() - 1));
        return i32(list.size() - 1);
    }
    [[nodiscard]] usize size() const { return list.size(); }
};

struct CodeRefs {
    Ordinals<i32> globals, strings;
    Ordinals<Function*> callees;
};

struct KeyWords {
    Vec<u64> w;
    KeyWords& add_u64(u64 v) {
        w.push_back(v);
        return *this;
    }
    KeyWords& field(StringView s) {
        w.push_back(s.size());
        usize at = w.size();
        w.resize(at + (s.size() + 7) / 8, 0);
        if (!s.empty()) std::memcpy(w.data() + at, s.data(), s.size());
        return *this;
    }
};

void key_u64(KeyWords& h, u64 v) { h.add_u64(v); }
template <class T>
void key_bytes(KeyWords& h, const Vec<T>& v) {
    h.field(StringView(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T)));
}

void key_pieces(KeyWords& h, const Function& f) {
    h.add_u64(f.ret_pieces.size());
    for (const Function::RetPiece& r : f.ret_pieces)
        key_u64(h, u64(r.offset) | u64(u8(r.mem)) << 8 | u64(r.sign) << 16);
    h.add_u64(f.arg_pieces.size());
    for (const Function::ArgPiece& a : f.arg_pieces)
        key_u64(h, u64(a.param) | u64(a.align) << 8 | u64(a.p.offset) << 16 | u64(u8(a.p.mem)) << 24
                       | u64(a.p.sign) << 32);
}

u64 key_flags(const Function& f) {
    return u64(f.writes_other) | u64(f.raises_isa) << 1 | u64(f.avx512_target) << 2 | u64(f.is_runtime) << 3 | u64(f.grows) << 4
         | u64(f.declared_inline) << 5 | u64(f.in_class) << 6 | u64(f.always_inline) << 7 | u64(f.never_entered) << 8
         | u64(f.reg_ret) << 9 | u64(f.has_call_hi) << 10 | u64(f.weak_inline) << 11
         | u64(u8(f.allocator)) << 16 | u64(f.attrs) << 24 | u64(u8(f.dispatch_arg)) << 40
         | u64(f.ret_align) << 48 | u64(u8(f.ret_ty)) << 56;
}

void key_signature(KeyWords& h, const Function& f) {
    h.field(f.name);
    key_bytes(h, f.no_capture);
    key_u64(h, f.written_params);
    key_u64(h, key_flags(f) | u64(f.reachable) << 12);
    key_bytes(h, f.restrict_params);
    key_bytes(h, f.params);
    key_pieces(h, f);
    key_u64(h, u64(f.byval_plan));
    h.add_u64(f.local_consts.size());
    for (const Vec<u8>& c : f.local_consts) key_bytes(h, c);
}

void key_string(KeyWords& h, const Module& m, i64 s) {
    if (s < 0 || u64(s) >= m.strings.size()) return key_u64(h, ~u64{0});
    h.field(m.strings[s]);
}

void key_global(KeyWords& h, const Module& m, i64 g, bool bytes, const CodeRefs* refs = nullptr) {
    if (g < 0 || u64(g) >= m.globals.size()) return key_u64(h, ~u64{0});
    const Global& x = m.globals[g];
    usize dot = refs ? x.name.find_last_not_of("0123456789") : 0;
    h.field(dot + 1 < x.name.size() && dot && dot != StringView::npos && x.name[dot] == '.' ? StringView(x.name).substr(0, dot) : StringView(x.name));
    if (bytes) key_bytes(h, x.data);
    key_u64(h, u64(x.size) | u64(x.align) << 32);
    key_u64(h, u64(x.zero) | u64(x.tls) << 1);
    if (bytes) {
        key_u64(h, x.relocs.size());
        for (const Global::Reloc& r : x.relocs) {
            key_u64(h, r.offset);
            if (!refs || (r.string_index < 0) == (r.global_index < 0))
                key_u64(h, u64(r.string_index)), key_u64(h, u64(r.global_index));
            else if (r.string_index >= 0)
                key_string(h, m, r.string_index), key_u64(h, u64(refs->strings.find(r.string_index)) << 2 | 1);
            else
                key_global(h, m, r.global_index, false, refs), key_u64(h, u64(refs->globals.find(r.global_index)) << 2 | 2);
            key_u64(h, u64(r.addend));
        }
    }
}

template <bool exact>
Hash128 code_key_t(const Function& f, const Module& m, const CodegenOptions& o, StringView salt, CodeRefs& refs,
                   bool portable) {
    static thread_local KeyWords h;
    h.w.clear();
    h.field("ftlc a64 function code 1").field(salt);
    key_u64(h, u64(o.optimize) | u64(o.stack_protector) << 5 | u64(o.frame_pointer) << 9 | u64(o.pie) << 10
                   | u64(o.a64_pac) << 11 | u64(o.a64_bti) << 12 | u64(target_os_macos) << 13);
    key_u64(h, u64(m.null_checks) << 5 | u64(m.optimize_size) << 6);
    key_signature(h, f);
    if constexpr (exact) key_u64(h, u64(f.user_body));
    if (o.stack_protector && o.stack_chk_fail) refs.callees.ordinal(o.stack_chk_fail);
    if constexpr (target_os_macos) {
        if (o.stack_protector) {
            if (auto g = find(m.globals, "__stack_chk_guard", &Global::name); g != m.globals.end())
                refs.globals.ordinal(i32(g - m.globals.begin()));
        }
        if (auto g = find(m.globals, "__ftl_tls_slot", &Global::name); g != m.globals.end())
            refs.globals.ordinal(i32(g - m.globals.begin()));
    }
    key_u64(h, u64(f.next_id));
    h.add_u64(f.blocks.size());
    for (const Block* b : f.blocks) {
        key_u64(h, u64(b->id) | u64(b->cold) << 32 | u64(b->in_handler) << 33);
        if constexpr (exact)
            key_u64(h, u64(b->dispatch) | u64(b->hint_cold) << 1 | u64(b->vector_loop) << 2), key_u64(h, b->count);
        key_u64(h, u64(b->rpo) | u64(u32(b->loop_depth)) << 32);
        key_u64(h, b->idom ? u64(b->idom->id) : ~u64{0});
        h.add_u64(b->preds.size());
        for (const Block* p : b->preds) key_u64(h, u64(p->id));
        h.add_u64(b->succs.size());
        for (const Block* p : b->succs) key_u64(h, u64(p->id));
        h.add_u64(b->insts.size());
        for (const Inst* i : b->insts) {
            key_u64(h, u64(u8(i->op)) | u64(u8(i->ty)) << 8 | u64(u8(i->mem)) << 16
                           | u64(i->mem_signed) << 24 | u64(i->dead) << 25 | u64(i->nsw) << 26 | u64(i->fresh) << 27
                           | u64(i->lifetime) << 28 | u64(i->boolean) << 29 | u64(i->tbaa) << 32
                           | u64(i->align_log) << 40 | std::min<u64>(i->ops.size(), 0xffff) << 48);
            if (i->ops.size() >= 0xffff) key_u64(h, i->ops.size());
            if constexpr (exact)
                key_u64(h, u64(i->inbounds) | u64(i->unpredictable) << 1 | u64(i->extent) << 2 | u64(i->int_addr) << 3);
            key_u64(h, u64(u32(i->id)) | u64(i->block ? i->block->id : -1) << 32);
            if (i->op == Op::Call) {
                if (!i->callee) key_u64(h, ~u64{0});
                else {
                    usize n = refs.callees.size();
                    auto k = usize(refs.callees.ordinal(i->callee));
                    key_u64(h, u64(k) | u64(i->callee == &f) << 40);
                    if (refs.callees.size() > n) {
                        const Function& c = *i->callee;
                        h.field(c.name);
                        key_u64(h, u64(c.attrs) | u64(c.reg_ret) << 16 | u64(c.is_runtime) << 17
                                       | u64(c.fnptr_table.size()) << 18 | u64(c.fnptr_unchecked) << 63);
                        if constexpr (exact) key_u64(h, u64(u8(c.dispatch_arg)));
                    }
                }
            } else if (!portable
                       || !(i->op == Op::GlobalAddr || i->op == Op::StrAddr || (i->op == Op::VConst && i->imm >= 0))) {
                key_u64(h, u64(i->imm));
            }
            if ((i->op == Op::GlobalAddr || i->op == Op::VConst) && i->imm >= 0) {
                usize n = refs.globals.size();
                key_u64(h, u64(refs.globals.ordinal(i32(i->imm))));
                if (refs.globals.size() > n || i->op == Op::VConst)
                    key_global(h, m, i->imm, i->op == Op::VConst, portable ? &refs : nullptr);
            } else if (i->op == Op::StrAddr) {
                usize n = refs.strings.size();
                key_u64(h, u64(refs.strings.ordinal(i32(i->imm))));
                if (refs.strings.size() > n) key_string(h, m, i->imm);
            } else if (is_asm(i, AsmOp::Blob) || is_asm(i, AsmOp::NakedBlob)) {
                key_string(h, m, asm_arg(i));
            }
            auto op_id = [](const Inst* x) { return x ? u64(u32(x->id)) : u64{0xffffffff}; };
            usize n = i->ops.size(), k = 0;
            for (; k + 1 < n; k += 2) key_u64(h, op_id(i->ops[k]) | op_id(i->ops[k + 1]) << 32);
            if (k < n) key_u64(h, op_id(i->ops[k]));
        }
    }
    h.add_u64(f.switches.size());
    for (const SwitchTable& t : f.switches)
        key_u64(h, u64(t.begin) | u64(t.end) << 32), key_u64(h, u64(t.weights) | u64(t.in_range) << 32);
    h.add_u64(f.switch_cases.size());
    for (const SwitchCase& c : f.switch_cases) key_u64(h, c.lo), key_u64(h, c.hi), key_u64(h, c.succ);
    key_bytes(h, f.switch_weights);
    return Hasher().add(StringView(reinterpret_cast<const char*>(h.w.data()), h.w.size() * 8)).finish();
}
Hash128 code_key(const Function& f, const Module& m, const CodegenOptions& o, StringView salt, CodeRefs& refs,
                 bool portable = false, bool exact = true) {
    return exact ? code_key_t<true>(f, m, o, salt, refs, portable) : code_key_t<false>(f, m, o, salt, refs, portable);
}

void code_put(String& out, u64 v) { out.append(reinterpret_cast<const char*>(&v), 8); }

String encode_code(const FuncCode& fc, const CodeRefs& refs) {
    String out;
    code_put(out, fc.a.code.size());
    out.append(reinterpret_cast<const char*>(fc.a.code.data()), fc.a.code.size());
    code_put(out, fc.data.size());
    for (DataFix r : fc.data) {
        if (r.index >= 0 || r.is_string) {
            i32 k = (r.is_string ? refs.strings : refs.globals).find(r.index);
            if (k < 0) return {};
            r.index = k;
        }
        code_put(out, r.at);
        code_put(out, u64(i64(r.index)));
        code_put(out, u64(r.addend));
        code_put(out, u64(r.is_string) | u64(u8(r.kind)) << 8);
    }
    code_put(out, fc.calls.size());
    for (const CallFix& c : fc.calls) {
        i32 k = refs.callees.find(c.target);
        if (k < 0) return {};
        code_put(out, c.at);
        code_put(out, u64(k));
    }
    return out;
}

bool decode_code(StringView in, const CodeRefs& refs, FuncCode& fc) {
    auto get = [&](u64& v) {
        if (in.size() < 8) return false;
        std::memcpy(&v, in.data(), 8);
        in.remove_prefix(8);
        return true;
    };
    u64 n = 0;
    if (!get(n) || n > in.size()) return false;
    fc.a.code.resize(n);
    if (n) std::memcpy(fc.a.code.data(), in.data(), n);
    in.remove_prefix(n);
    if (!get(n)) return false;
    for (u64 k = 0; k < n; ++k) {
        u64 at, index, addend, bits;
        if (!get(at) || !get(index) || !get(addend) || !get(bits) || at + 4 > fc.a.code.size()) return false;
        bool is_str = (bits & 1) != 0;
        auto kind = static_cast<RelocKind>(bits >> 8 & 0xFF);
        i32 idx = i32(i64(index));
        if (idx >= 0 || is_str) {
            const Vec<i32>& list = (is_str ? refs.strings : refs.globals).list;
            if (idx < 0 || usize(idx) >= list.size()) return false;
            idx = list[idx];
        }
        fc.data.push_back({u32(at), idx, i64(addend), is_str, kind});
    }
    if (!get(n)) return false;
    for (u64 k = 0; k < n; ++k) {
        u64 at, c;
        if (!get(at) || !get(c) || c >= refs.callees.size() || at + 4 > fc.a.code.size()) return false;
        fc.calls.push_back({u32(at), refs.callees.list[c]});
    }
    return in.empty();
}

struct RtMemoEntry {
    u64 lo, hi;
    u32 at, size;
};
#ifdef FTLC_RTMEMO_IMAGE
#define FTLC_RTMEMO_INC "rtmemo.inc"
#include FTLC_RTMEMO_INC
#else
constexpr char rtmemo_digest[] = "";
constexpr RtMemoEntry rtmemo_entries[1] = {};
constexpr usize rtmemo_count = 0;
constexpr char rtmemo_bytes[] = "";
constexpr u64 rtmemo_names[1] = {};
constexpr usize rtmemo_name_count = 0;
#endif
#include "ftlc_src_digest.h"

u64 memo_name(const Function& f, int level) { return Hasher().add(f.name).add_u64(u64(level)).finish().lo; }

struct MemoPending {
    u64 name;
    Hash128 key, key_mem;
    CodeRefs refs;
    StringView stored;
    Hash128 stored_key;
    String owned;
    String pack_key;
    bool from_pack = false;
    Vec<Function*> mem;
};

CodeRefs memo_refs_mem(const MemoPending& p) {
    CodeRefs r = p.refs;
    for (Function* g : p.mem) r.callees.ordinal(g);
    return r;
}

String read_memo_file(const String& path) {
    String out;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return out;
    char buf[65536];
    for (isize n; (n = ::read(fd, buf, sizeof buf)) > 0;) out.append(buf, usize(n));
    ::close(fd);
    return out;
}

void key_callee_facts(KeyWords& h, const Function& c) {
    h.field(c.name);
    key_bytes(h, c.no_capture);
    key_u64(h, c.written_params);
    key_u64(h, key_flags(c) | u64(c.exc_entry_clear) << 12 | u64(c.keeps_exc_flag) << 13 | u64(c.exc_always) << 14
                   | u64(c.loops) << 15);
    key_u64(h, u64(c.ret_bool) | u64(c.vec_alloc) << 1 | u64(c.calls_vec_alloc) << 2 | u64(c.user_body) << 3
                   | u64(c.undefined) << 4 | u64(c.tmpl_inst) << 5 | u64(c.naked_asm) << 6 | u64(c.fnptr_thunk) << 7
                   | u64(c.fnptr_unchecked) << 8 | u64(c.may_div) << 9 | u64(c.stack_vectors) << 10
                   | u64(c.calls_setjmp) << 11 | u64(c.dispatch_targets) << 16 | u64(c.sret_size) << 32);
    key_bytes(h, c.restrict_params);
    key_bytes(h, c.deref_params);
    key_bytes(h, c.params);
    key_pieces(h, c);
    h.add_u64(c.fnptr_table.size());
    for (const Function* t : c.fnptr_table) h.field(t ? StringView(t->name) : StringView());
}

void key_reached_globals(KeyWords& h, const Module& m, const CodeRefs& refs) {
    const Vec<i32>& named = refs.globals.list;
    Vec<i32> reached = named;
    UnorderedMap<i32, usize> seen;
    for (i32 g : named) seen.try_emplace(g, seen.size());
    for (usize k = 0; k < reached.size(); ++k) {
        auto g = usize(reached[k]);
        const Global& x = m.globals[g];
        if (k >= named.size())
            key_global(h, m, reached[k], true, &refs), key_u64(h, u64(x.readonly) | u64(x.lazy_guard) << 1);
        if (!x.readonly && (g >= m.written_globals.size() || m.written_globals[g])) continue;
        for (const Global::Reloc& r : x.relocs)
            if (r.global_index >= 0) {
                auto [it, fresh] = seen.try_emplace(r.global_index, seen.size());
                key_u64(h, it->second);
                if (fresh) reached.push_back(r.global_index);
            }
    }
}

void memo_done(const Function& f, MemoPending& p, const FuncCode& out) {
    FuncMemo* fm = func_memo;
    if (!f.local_consts.empty() || f.asm_impossible_at) return;
    if (p.stored.empty() && fm->disk.empty() && fm->record.empty()) return;
    CodeRefs mem = f.byte_loop && !p.mem.empty() ? memo_refs_mem(p) : CodeRefs();
    String now = encode_code(out, f.byte_loop && !p.mem.empty() ? mem : p.refs);
    if (now.empty()) return;
    Hash128 key = f.byte_loop ? p.key_mem : p.key;
    if (!p.stored.empty()) {
        if (now != p.stored || (p.stored_key != Hash128{} && key != p.stored_key))
            fatal("{} of '{}' differs from its code generated now",
                  p.from_pack ? "FTLC_CACHE_VERIFY: the cached code" : "FTLC_RTMEMO_VERIFY: the memo's code",
                  f.name);
        if (!p.from_pack) ++fm->hits;
        return;
    }
    if (!fm->disk.empty()) write_file_atomically(fm->disk + p.key.hex(), now, true);
    if (!fm->record.empty())
        write_file_atomically(fm->record + "/" + key.hex() + "." + hash128(now).hex(), now, true),
            write_file_atomically(fm->record + "/name-" + Hash128{p.name, 0}.hex().substr(16), key.hex(), true);
}

void code_of(Function& f, const Module& m, const CodegenOptions& opts, FuncCode& out) {
    FuncCodeCache* c = func_code_cache;
    if (!c || opts.debug || (m.asm_fixes && m.asm_fixes->contains(&f)))
        return generate(&f, m, out, opts);
    CodeRefs refs;
    Hash128 h = code_key(f, m, opts, c->salt, refs);
    String key(16, '\0');
    std::memcpy(key.data(), &h.lo, 8);
    std::memcpy(key.data() + 8, &h.hi, 8);
    auto it = c->old.find(key);
    if (it != c->old.end() && decode_code(it->second, refs, out)) {
        ++c->hits;
        if (c->verify) {
            FuncCode fresh;
            generate(&f, m, fresh, opts);
            String now = encode_code(fresh, refs), was = encode_code(out, refs);
            if (now != was)
                fatal("FTLC_CACHE_VERIFY: the cached code of '%s' differs from its code generated now", f.name.c_str());
        }
        out.cached = {std::move(key), {}, it->second};
        return;
    }
    out = FuncCode();
    ++c->misses;
    generate(&f, m, out, opts);
    out.cached = {std::move(key), encode_code(out, refs), {}};
}

}

FuncMemo* func_memo = nullptr;

void FuncMemo::init() {
    record.clear(), image = verify = false;
    disk.clear();
    if (const char* d = std::getenv("FTLC_OPTMEMO"); d && *d)
        disk = String(d) + "/" + String(FTLC_SRC_DIGEST).substr(0, 16) + "/";
    if (const char* r = std::getenv("FTLC_RTMEMO_RECORD"); r && *r) {
        record = r;
        write_file_atomically(record + "/digest", FTLC_SRC_DIGEST, true);
    }
    const char* v = std::getenv("FTLC_RTMEMO_VERIFY");
    verify = v && *v && std::strcmp(v, "0") != 0;
    image = rtmemo_count && std::strcmp(rtmemo_digest, FTLC_SRC_DIGEST) == 0;
}

bool Executable::memo(IR::Function& f, int level) {
    FuncMemo* fm = func_memo;
    FuncCodeCache* cc = func_code_cache;
    if (level <= 0) cc = nullptr;
    bool disk = fm && !fm->disk.empty(), all = disk || cc;
    if (!fm || !(fm->image || !fm->record.empty() || all) || opts_.debug || opts_.symbols || (!f.c_runtime && !all)
        || f.profiled || !f.local_consts.empty() || f.naked_asm || (m_->asm_fixes && m_->asm_fixes->contains(&f)))
        return false;
    if (f.is_runtime && !f.user_body
        && (f.name == "setjmp" || f.name == "sigsetjmp" || f.name == "longjmp" || f.name == "__ftl_host_entry"
            || f.name == "__ftl_sig_tramp" || f.name == "memcpy" || f.name == "memset" || f.name == "memmove"
            || f.name == "__ftl_vdso_call" || f.name == "__ftl_fnptr_raw" || f.name == "__ftl_clone"
            || f.name == "__ftl_spawn_clone"))
        return false;
    u64 name = memo_name(f, level);
    if (!all && fm->record.empty() && !std::binary_search(rtmemo_names, rtmemo_names + rtmemo_name_count, name))
        return false;
    const Module& m = *m_;
    auto* p = new MemoPending;
    p->name = name;
    auto make_key = [&](bool exact) {
        p->refs = CodeRefs();
        Hash128 code = code_key(f, m, opts_, "", p->refs, true, exact);
        static thread_local KeyWords h;
        h.w.clear();
        h.field("ftlc a64 function memo 1").add_u64(code.lo).add_u64(code.hi);
        key_u64(h, u64(level) | u64(sanitize.checks) << 8 | u64(sanitize.abort) << 40);
        key_u64(h, u64(sanitize.trap) | u64(signed_wrap) << 1 | u64(rounding_math) << 2 | u64(profiling) << 3
                       | u64(m.main == &f) << 5 | u64(f.reachable) << 6 | u64(sanitize.cxx20_shift) << 7
                       | u64(plain_char_signed) << 8 | u64(f.o0_vector) << 9);
        key_u64(h, u64(m.exc_flag >= 0));
        key_global(h, m, m.exc_flag, true, &p->refs);
        if (exact) {
            key_callee_facts(h, f);
            key_u64(h, u64(f.may_rem) | u64(f.constant_p) << 1 | u64(f.no_popcnt) << 2 | u64(f.float_selects) << 3
                           | u64(m.gnu_vectors) << 4 | u64(f.align) << 8);
        }
        bool trig = false, trig2 = false;
        for (Function* c : p->refs.callees.list) {
            if (c->undefined) return false;
            key_callee_facts(h, *c);
            trig |= c->is_runtime && (c->name == "sinf" || c->name == "cosf");
            trig2 |= c->is_runtime && (c->name == "sin" || c->name == "cos");
        }
        for (i32 g : p->refs.globals.list) {
            const Global& x = m.globals[g];
            auto at = [](const Vec<u8>& v, i32 k) { return usize(k) < v.size() ? u64(v[k]) : 2; };
            key_global(h, m, g, x.readonly || at(m.written_globals, g) != 1, &p->refs);
            key_u64(h, u64(x.readonly) | u64(x.lazy_guard) << 1 | at(m.written_globals, g) << 8
                           | at(m.address_taken_globals, g) << 16);
            for (const Global::Reloc& r : x.relocs)
                if (r.global_index >= 0)
                    key_global(h, m, r.global_index, false, &p->refs), key_u64(h, at(m.written_globals, r.global_index));
                else if (r.string_index >= 0) h.field(m.strings[r.string_index]);
        }
        if (exact) key_reached_globals(h, m, p->refs);
        usize at = 0;
        auto runtime_calls = [&](bool mem, Hasher with) {
            for (const Function* g : s_->memo_calls) {
                int t = g->name == "__ftl_sincosf2" ? trig : g->name == "__ftl_sincos2" ? trig2 : -1;
                if (exact ? !mem && t != 0 : level > 0 && (t >= 0 ? t && !mem : g->name != "__ftl_fd_write" && mem))
                    h.field(g->name).add_u64(u64(g->user_body) | u64(g->params.size()) << 1);
            }
            return with.add(StringView(reinterpret_cast<const char*>(h.w.data() + at), (h.w.size() - at) * 8)).finish();
        };
        p->key = runtime_calls(false, Hasher()), at = h.w.size();
        p->key_mem = !exact && level > 0 ? runtime_calls(true, Hasher().add_u64(p->key.lo).add_u64(p->key.hi)) : p->key;
        p->mem.clear();
        for (const Function* g : s_->memo_calls)
            if (!exact && level > 0 && (g->name == "memset" || g->name == "memmove"))
                p->mem.push_back(const_cast<Function*>(g));
        if (exact) p->stored_key = {};
        return true;
    };
    if (!make_key(!f.c_runtime)) return delete p, false;
    for (Hash128 k : {p->key, p->key_mem}) {
        const RtMemoEntry* end = rtmemo_entries + rtmemo_count;
        const RtMemoEntry* e = std::lower_bound(rtmemo_entries, end, k, [](const RtMemoEntry& x, Hash128 k) {
            return x.hi != k.hi ? x.hi < k.hi : x.lo < k.lo;
        });
        if (fm->image && e != end && e->lo == k.lo && e->hi == k.hi) {
            StringView bytes(rtmemo_bytes + e->at, e->size);
            auto* out = new FuncCode;
            CodeRefs mem = k == p->key_mem && !p->mem.empty() ? memo_refs_mem(*p) : CodeRefs();
            if (!decode_code(bytes, k == p->key_mem && !p->mem.empty() ? mem : p->refs, *out)) {
                delete out;
            } else if (!fm->verify) {
                ++fm->hits;
                out->code_hash = std::hash<StringView>{}(
                    {reinterpret_cast<const char*>(out->a.code.data()), out->a.code.size()});
                f.code = out;
                delete p;
                return true;
            } else {
                delete out;
                p->stored = bytes, p->stored_key = k;
                break;
            }
        }
        if (level <= 0 || p->key_mem == p->key) break;
    }
    if (all && f.c_runtime && !make_key(true)) return delete p, false;
    if (disk) {
        p->owned = read_memo_file(fm->disk + p->key.hex());
        auto* out = p->owned.empty() ? nullptr : new FuncCode;
        if (out && !decode_code(p->owned, p->refs, *out)) {
            delete out;
        } else if (out && !fm->verify) {
            ++fm->hits;
            out->code_hash = std::hash<StringView>{}(
                {reinterpret_cast<const char*>(out->a.code.data()), out->a.code.size()});
            f.code = out;
            delete p;
            return true;
        } else if (out) {
            delete out;
            p->stored = p->owned;
        }
    }
    if (cc && p->stored.empty()) {
        Hash128 k = Hasher().add(cc->salt).add_u64(p->key.lo).add_u64(p->key.hi).finish();
        p->pack_key.assign(16, '\0');
        std::memcpy(p->pack_key.data(), &k.lo, 8);
        std::memcpy(p->pack_key.data() + 8, &k.hi, 8);
        auto it = cc->old.find(p->pack_key);
        auto* out = it == cc->old.end() ? nullptr : new FuncCode;
        if (out && !decode_code(it->second, p->refs, *out)) {
            delete out;
        } else if (out && !cc->verify) {
            ++cc->hits;
            out->code_hash = std::hash<StringView>{}(
                {reinterpret_cast<const char*>(out->a.code.data()), out->a.code.size()});
            out->cached = {std::move(p->pack_key), {}, it->second};
            f.code = out;
            delete p;
            return true;
        } else if (out) {
            ++cc->hits;
            delete out;
            p->stored = it->second, p->from_pack = true;
        }
    }
    if (!all && fm->record.empty() && p->stored.empty()) return delete p, false;
    f.memo = p;
    return false;
}

void Executable::take(IR::Function& f) {
    auto* code = new FuncCode;
    FuncCode& out = *code;
    f.code = code;
    auto* p = static_cast<MemoPending*>(f.memo);
    if (p && !p->pack_key.empty()) {
        ++func_code_cache->misses;
        generate(&f, *m_, out, opts_);
        bool keep = f.local_consts.empty() && !f.asm_impossible_at;
        out.cached = {std::move(p->pack_key), keep ? encode_code(out, p->refs) : String(), {}};
    } else {
        code_of(f, *m_, opts_, out);
    }
    if (p) memo_done(f, *p, out), delete p, f.memo = nullptr;
    if (!opts_.debug && !opts_.symbols)
        out.code_hash = std::hash<StringView>{}({reinterpret_cast<const char*>(out.a.code.data()), out.a.code.size()});
}

bool Executable::take_copy(IR::Function& dup, const IR::Function& rep) {
    const auto* r = static_cast<const FuncCode*>(rep.code);
    if (!r) return false;
    auto* c = new FuncCode;
    c->a = r->a, c->data = r->data, c->calls = r->calls, c->code_hash = r->code_hash;
    dup.code = c;
    return true;
}

bool Executable::same_code(const IR::Function& a, const IR::Function& b) {
    const FuncCode &x = *static_cast<const FuncCode*>(a.code), &y = *static_cast<const FuncCode*>(b.code);
    auto df = [](const DataFix& r) { return std::tuple(r.at, r.index, r.addend, r.is_string, r.kind); };
    auto cf = [](const CallFix& c) { return std::tuple(c.at, c.target); };
    auto bytes = [](const FuncCode& c) {
        return StringView(reinterpret_cast<const char*>(c.a.code.data()), c.a.code.size());
    };
    return bytes(x) == bytes(y) && x.code_hash == y.code_hash
        && std::ranges::equal(x.data, y.data, {}, df, df) && std::ranges::equal(x.calls, y.calls, {}, cf, cf);
}

Executable::CodeFacts Executable::code_facts(const IR::Function& f) {
    return {u32(static_cast<const FuncCode*>(f.code)->a.code.size()), 0, 0};
}

void Executable::write(const char* path) {
    IR::Module& m = *m_;
    LinkImage link;
    link.tcb = s_->tcb;
    link.pie_relocs = s_->pie_relocs;
    link.pie = opts_.pie;
    link.a64_pac = opts_.a64_pac;
    link.a64_bti = opts_.a64_bti;
    link.debug = opts_.debug, link.input = opts_.input, link.cxx = opts_.cxx;
    link.symbols = opts_.symbols;
    Vec<u8> text = std::move(s_->entry.a.code);
    auto add = [&](usize base, const Vec<DataFix>& data, const Vec<CallFix>& calls, const IR::Function* f) {
        for (const DataFix& d : data) {
            i32 index = d.index < 0 && !d.is_string ? f->local_const_globals[-1 - d.index] : d.index;
            link.relocs.push_back({u32(base + d.at), d.kind,
                                   d.is_string, index, d.addend});
        }
        for (const CallFix& c : calls)
            link.relocs.push_back({u32(base + c.at), RelocKind::A64Call26, false, -1, 0, c.target});
    };
    add(0, s_->entry.data, s_->entry.calls, nullptr);
    for (usize k = 0; k < m.funcs.size(); ++k) {
        Unique<FuncCode> owned(static_cast<FuncCode*>(m.funcs[k]->code));
        m.funcs[k]->code = nullptr;
        FuncCode& fc = *owned;
        if (fc.a.code.empty()) continue;
        u32 al = max<u32>(16, m.funcs[k]->align);
        link.code_align = max(link.code_align, al);
        while (text.size() % al) {
            u32 w = nop();
            for (int j = 0; j < 4; ++j) text.push_back(u8(w >> (8 * j)));
        }
        usize base = text.size();
        m.funcs[k]->text_pos = i64(base);
        text.insert(text.end(), fc.a.code.begin(), fc.a.code.end());
        add(base, fc.data, fc.calls, m.funcs[k]);
        if (func_code_cache && !fc.cached.key.empty()) func_code_cache->fresh.push_back(std::move(fc.cached));
    }
    link.code = text.data(), link.code_size = text.size();
    write_executable(path, link, m);
}

}
