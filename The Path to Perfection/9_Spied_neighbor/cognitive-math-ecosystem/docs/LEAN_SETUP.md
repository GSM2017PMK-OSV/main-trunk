# Установка Lean 4

## Установка
### VS Code: расширение Lean 4 (leanprover) — автоустановка elan.

### Командная строка:
Linux/macOS:
    curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
    source $HOME/.elan/env
Windows PowerShell:
    curl -O --location https://elan.lean-lang.org/elan-init.ps1
    powershell -ExecutionPolicy Bypass -f elan-init.ps1
    del elan-init.ps1

## Проверка
    elan --version
    lake --version

## Зеркало SJTU
Windows:
    curl -O --location https://s3.jcloud.sjtu.edu.cn/899a892efef34b1b944a19981040f55b-oss01/elan/elan/releases/download/v3.1.1/elan-x86_64-pc-windows-msvc.zip
    unzip -o elan-x86_64-pc-windows-msvc.zip
    .\elan-init.exe
Linux:
    wget https://mirror.sjtu.edu.cn/elan/elan-x86_64-unknown-linux-gnu.tar.gz
    tar xzf elan-x86_64-unknown-linux-gnu.tar.gz
    ./elan-init

## Mathlib (опционально)
    printf 'leanprover/lean4:stable\n' > lean-toolchain
    cat > lakefile.toml << 'EOF'
    name = "cme"
    defaultTargets = ["CME"]
    [[require]]
    name = "mathlib"
    scope = "leanprover-community"
    [[lean_lib]]
    name = "CME"
    EOF
    lake update
    lake exe cache get
