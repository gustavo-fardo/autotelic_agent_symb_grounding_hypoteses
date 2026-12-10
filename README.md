# autotelic_agent_symb_grounding_hypoteses

## Instalação

### Clingo
```bash
sudo add-apt-repository ppa:potassco/stable
sudo apt update
sudo apt install clingo
```

### FastLAS
Instalar `FastLAS_v2.2.0-ubuntu-x86-64.tar.gz` da [página de releases](https://github.com/spike-imperial/FastLAS/releases)

```bash
tar -xvzf FastLAS_v2.2.0-ubuntu-x86-64.tar.gz
sudo mv FastLAS /usr/local/bin
```

### Python
```bash
pip install -r requirements.txt
```

## Execução

### Gerar aquivos .las

```bash
python translate_trajectories_to_las
```

### Executar inferência de hipóteses

```bash
FastLAS <arquivo>.las
```

#### Opções avançadas

```bash
FastLAS <arquivo>.las --debug # Execução detalhada
FastLAS <arquivo>.las --output-solve-program # Debugar execuções com UNSATISFIABLE, por ex
```