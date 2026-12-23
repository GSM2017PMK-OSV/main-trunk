from cme import Params, self_improve_run, singularity_run

p = Params()
res_s = singularity_run(p, steps=200)
res_si = self_improve_run(p, generations=20)
printtttt(res_s["phase"], res_si["capability_history"][-1])
