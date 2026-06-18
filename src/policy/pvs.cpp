#include <utility>
#include "state.hpp"
#include "pvs.hpp"


static bool is_noisy_move(State* state, const Move& action){
    int self = state->player;
    int opp = 1 - self;
    int from_r = (int)action.first.first;
    int from_c = (int)action.first.second;
    int to_r = (int)action.second.first;
    int to_c = (int)action.second.second;

    if(state->piece_at(opp, to_r, to_c) > 0){
        return true;
    }

    int piece = state->piece_at(self, from_r, from_c);
    return piece == 1 && (to_r == 0 || to_r == state->board_h() - 1);
}


int PVS::quiescence(
    State *state,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    int q_depth,
    SearchContext& ctx,
    const PVSParams& p
){
    ctx.nodes++;
    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }
    if(ctx.stop){
        return 0;
    }

    if(!state->legal_actions.size()){
        state->get_legal_actions();
    }

    if(state->game_state == WIN){
        return P_MAX - ply;
    }

    if(state->game_state == DRAW){
        return 0;
    }

    int stand_pat = state->evaluate(
        p.use_kp_eval, p.use_eval_mobility, &history
    );
    if(stand_pat >= beta){
        return beta;
    }
    if(stand_pat > alpha){
        alpha = stand_pat;
    }
    if(q_depth <= 0){
        return alpha;
    }

    int best_score = stand_pat;
    for(auto& action : state->legal_actions){
        if(!is_noisy_move(state, action)){
            continue;
        }

        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        int raw;
        int score;
        if(same){
            raw = quiescence(next, alpha, beta, history, ply + 1, q_depth - 1, ctx, p);
            score = raw;
        }else{
            raw = quiescence(next, -beta, -alpha, history, ply + 1, q_depth - 1, ctx, p);
            score = -raw;
        }

        delete next;

        if(score > best_score){
            best_score = score;
        }
        if(score > alpha){
            alpha = score;
        }
        if(alpha >= beta){
            break;
        }
    }

    return best_score;
}


/*============================================================
 * PVS - principal variation search
 *
 * First child: full alpha-beta window.
 * Later children: null-window test, then full re-search only if needed.
 *============================================================*/
int PVS::eval_ctx(
    State *state,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const PVSParams& p
){
    ctx.nodes++;
    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }
    if(ctx.stop){
        return 0;
    }

    if(!state->legal_actions.size()){
        state->get_legal_actions();
    }

    if(state->game_state == WIN){
        return P_MAX - ply;
    }

    if(state->game_state == DRAW){
        return 0;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }
    history.push(state->hash());

    if(depth <= 0){
        int score;
        if(p.use_quiescence){
            score = quiescence(
                state, alpha, beta, history, ply, p.quiescence_depth, ctx, p
            );
        }else{
            score = state->evaluate(
                p.use_kp_eval, p.use_eval_mobility, &history
            );
        }
        history.pop(state->hash());
        return score;
    }

    int best_score = M_MAX;
    bool first_child = true;

    for(auto& action : state->legal_actions){
        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        int score;
        if(first_child){
            int raw;
            if(same){
                raw = eval_ctx(next, depth - 1, alpha, beta, history, ply + 1, ctx, p);
                score = raw;
            }else{
                raw = eval_ctx(next, depth - 1, -beta, -alpha, history, ply + 1, ctx, p);
                score = -raw;
            }
            first_child = false;
        }else{
            int raw;
            if(same){
                raw = eval_ctx(next, depth - 1, alpha, alpha + 1, history, ply + 1, ctx, p);
                score = raw;
                if(score > alpha && score < beta){
                    score = eval_ctx(next, depth - 1, alpha, beta, history, ply + 1, ctx, p);
                }
            }else{
                raw = eval_ctx(next, depth - 1, -alpha - 1, -alpha, history, ply + 1, ctx, p);
                score = -raw;
                if(score > alpha && score < beta){
                    raw = eval_ctx(next, depth - 1, -beta, -alpha, history, ply + 1, ctx, p);
                    score = -raw;
                }
            }
        }

        delete next;

        if(score > best_score){
            best_score = score;
        }
        if(score > alpha){
            alpha = score;
        }
        if(alpha >= beta){
            break;
        }
    }

    history.pop(state->hash());
    return best_score;
}


SearchResult PVS::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    ctx.reset();
    PVSParams p = PVSParams::from_map(ctx.params);
    SearchResult result;
    result.depth = depth;

    if(!state->legal_actions.size()){
        state->get_legal_actions();
    }

    int alpha = M_MAX;
    int beta = P_MAX;
    int best_score = M_MAX - 10;
    int move_index = 0;
    int total_moves = (int)state->legal_actions.size();
    bool first_child = true;

    for(auto& action : state->legal_actions){
        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        int score;
        if(first_child){
            int raw;
            if(same){
                raw = eval_ctx(next, depth - 1, alpha, beta, history, 1, ctx, p);
                score = raw;
            }else{
                raw = eval_ctx(next, depth - 1, -beta, -alpha, history, 1, ctx, p);
                score = -raw;
            }
            first_child = false;
        }else{
            int raw;
            if(same){
                raw = eval_ctx(next, depth - 1, alpha, alpha + 1, history, 1, ctx, p);
                score = raw;
                if(score > alpha && score < beta){
                    score = eval_ctx(next, depth - 1, alpha, beta, history, 1, ctx, p);
                }
            }else{
                raw = eval_ctx(next, depth - 1, -alpha - 1, -alpha, history, 1, ctx, p);
                score = -raw;
                if(score > alpha && score < beta){
                    raw = eval_ctx(next, depth - 1, -beta, -alpha, history, 1, ctx, p);
                    score = -raw;
                }
            }
        }

        delete next;

        if(score > best_score){
            best_score = score;
            result.best_move = action;

            if(p.report_partial && ctx.on_root_update){
               ctx.on_root_update({result.best_move, best_score, depth, move_index + 1, total_moves});
            }
        }
        if(score > alpha){
            alpha = score;
        }
        if(alpha >= beta){
            break;
        }

        move_index++;
    }

    result.score = best_score;
    result.seldepth = ctx.seldepth;
    result.nodes = ctx.nodes;
    if(total_moves > 0){
        result.pv = {result.best_move};
    }

    return result;
}


ParamMap PVS::default_params(){
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial", "true"},
        {"UseQuiescence", "true"},
        {"QuiescenceDepth", "4"},
    };
}

std::vector<ParamDef> PVS::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
        {"UseQuiescence", ParamDef::CHECK, "true"},
        {"QuiescenceDepth", ParamDef::SPIN, "4", 0, 8},
    };
}
