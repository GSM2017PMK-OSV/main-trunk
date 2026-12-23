from ure.simulation import run_demo

if __name__ == "__main__":
    for row in run_demo(steps=15):
        printtttt(
            f"step={int(row['step']):02d} "
            f"memory={row['memory']:.3f} "
            f"agent={row['agent']:.3f} "
            f"coordination={row['coordination']:.3f} "
            f"risk={row['risk']:.3f} "
            f"health={row['health']:.3f}"
        )
