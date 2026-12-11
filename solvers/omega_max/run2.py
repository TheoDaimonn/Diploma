# продолжение run1: новый цикл lr 2e-4 -> 1e-6 на 60000 эпох, лосс log I, без curriculum
import train_omax as T
T.train(T.HERE / "run2", epochs=60000, lr=2e-4, lr_min=1e-6, warmup=500, cur0=1.0, seed=1,
        init_from=T.HERE / "run1" / "best.pt", loss_kind="log")
