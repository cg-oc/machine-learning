<div align="center">
  <img src="figures/cabecalho_transp.png" alt="Cabeçalho" width="100%">
</div>

# A regularização L1 e L2 aplicada à regressão linear para a predição do índice de refração de materiais vítreos óxidos

Este repositório é o primeiro de dois projetos desenvolvidos para a disciplina de Aprendizado de Máquina, no segundo semestre do Bacharelado em Ciência e Tencologia na Ilum Escola de Ciência. 

Conforme o objetivo da entrega, buscou-se construir didaticamente a lógica e os conceitos necessários para os modelos regressivos de aprendizado de máquina com regularização Ridge e LASSO, partindo da regressão linear. Como demonstração prática, foram aplicados estes modelos para a predição do índice de refração de vidros óxidos, os quais foram induzidos a partir de dados composicionais com 42 mil exemplos. 

Tanto os modelos de encolhimento, como a regressão linear, demonstraram grande precisão na predição, atingindo um RMSE de 0.056 (u.a), o equivalente a 30% do desvio padrão da variável alvo dos dados de teste (com validação cruzada). Contudo, os primeiros apresentaram maior robustez ao convergir ao platô de estabilidade do desempenho com um número muito menor de exemplos de treino quando comparados à regressão linear.  

## 📖 Conteúdo 

<ul>
  <li> 📁 <b>Projeto</b>: contém os scripts, arquivos e dados utilizados no projeto.</li>
    <ul>
      <li> 📁 <b>figures</b>: contém as imagens de cabeçalho e de rodapé para o README e as demais utilizadas no notebook do projeto.</li>
      <li> 📁 <b>hpc_files</b>: contém scripts python (<code>.py</code>) shell (<code>.sh</code>) para trabalhos em ambiente HPC
      <ul>
      <li><code>job_decomp.sh</code> e <code>decomp.py</code>: Scripts para gerar curva de aprendizado dos modelos. </li>
      <li><code>job_nested_cv.sh</code> e <code>nested_cv.py</code>: Scripts para realizar validação cruzada sobre modelos (aninhada para RidgeCV e LassoCV).</li>
      </ul>
      <li> 📁 <b>data</b>: armazena todos os arquivos de dados e de aprendizado dos modelos, ambos em <code>.csv</code>, além  do arquivo <code>.pkl</code> de dados contendo o índice de refração de materiais</li>
      <li> 📁 <b>CEC</b>: contém figura <code>.png</code> do pôster elaborado para apresentação no CEC 2026, além de <code>.md</code> listando as referências.</li>      
      <li> 📄 <b>regularization_L1_L2.ipynb</b>: notebook Jupyter principal contendo toda a metodologia, análise e discussão dos resultados do projeto.</li>
      <li> 📄 <b>LICENSE</b>: licença de uso e distribuição do projeto.</li>
      <li> 📄 <b>README.md</b>: documentação principal do projeto.</li>
      <li> 🗒️ <b>requirements.txt</b>: arquivo contendo as bibliotecas e versões necessárias para executar o projeto.</li>
    </ul>
</ul>




## 📑 Sumário do notebook `Regularization_L1_L2`

1. 📈 Uma breve introdução à regressão linear 
2. 📺 Pondo em prática: Verificando a relação entre vendas e diferentes meios de publicidade 📺
3. 📊 Regressão linear múltipla 
4. ⚖️ Viés, variância e métodos de encolhimento 
5. 🧪 Pondo em prática: Dados sintéticos 🧪
6. 🫙 O índice de refração de vidros 
7. 📝 Considerações finais
- 🤖 Descrição do uso de IA neste trabalho
- 📚 Referências
- 🖇️ Apêndice


## 📦 Instalação

Clone o repositório e instale as dependências:

``bash
git clone https://github.com/cg-oc/machine-learning.git
cd machine-learning
pip install -r requirements.txt
``

## 🐍 Versão do Python e módulos

- Python: 3.13.7
- glasspy: 0.6.0 
- joblib: 1.5.2
- matplotlib: 3.11.2
- mlxtend: 0.25.0
- numpy: 2.5.3
- pandas: 3.0.6
- scikit_learn: 1.9.1
- seaborn: 0.13.2

## 📄 Licença

GNU General Public License v3.0

Leia o arquivo `LICENSE` para mais detalhes.


# Docente

<table>
  <td align="center">
      <a href="https://github.com/drcassar">
        <img src="https://avatars.githubusercontent.com/u/9871905?v=4" width="100px;" alt="Foto do docente Daniel Cassar no Github"/><br>
        <b>Prof. Dr. Daniel R. Cassar</b>
      </a>
    </td>
</table>


# Autor

<table>
  <td align="center">
      <a href="https://github.com/cg-oc">
        <img src="https://avatars.githubusercontent.com/u/166063037?v=4" width="100px;" alt="Foto do autor Carlos Gabriel"/><br>
        <b>Carlos Gabriel</b>
      </a>
    </td>
  <td></table>

  ## 🌟 Agradecimentos

  **Edélio Gabriel**
  - **GitHub:** [https://github.com/EdelioGabriel](https://github.com/EdelioGabriel)
  ---
  **João Pires**
  - **GitHub:** [https://github.com/joaosouza11](https://github.com/joaosouza11)
  ---
  **Jônatas Rafel**
  - **GitHub:** [https://github.com/jonatas727](https://github.com/jonatas727)
  ---
  **Rômulo Emanuel**
  - **GitHub:** [https://github.com/romulorcruz](https://github.com/romulorcruz)
  ---
  **Vinícius Marques**
  - **GitHub:** [https://github.com/ViniCutolo](https://github.com/ViniCutolo)
  ---


<div align="center">
  <img src="figures/rodape_eleicao.png" alt="Rodape" width="100%">
</div>