/**
 * Previsão de Salário com IA (TensorFlow.js)
 * Autor: Aluno
 * Data: Abril 2026
 */

async function treinarEPrever() {
    // Pegando elementos da tela
    const textoStatus = document.getElementById("status");
    const textoResultado = document.getElementById("resultado");

    // Pegando valor digitado pelo usuário (anos de experiência)
    const anosDigitados = Number(document.getElementById("anosExperiencia").value);

    // Validação: verifica se o usuário digitou algo válido
    if (isNaN(anosDigitados) || anosDigitados < 0) {
        textoStatus.innerText = "Status: Digite um número válido!";
        textoResultado.innerText = "";
        return;
    }

    textoStatus.innerText = "Status: Treinando a IA para prever salários...";

    try {
        // =========================
        // 1. CRIAR O MODELO (neurônio)
        // =========================
        const modelo = tf.sequential();
        modelo.add(tf.layers.dense({
            units: 1,
            inputShape: [1]
        }));

        // =========================
        // 2. COMPILAR O MODELO
        // =========================
        modelo.compile({
            loss: 'meanSquaredError',
            optimizer: 'sgd'
        });

        // =========================
        // 3. DADOS DE TREINO
        // X = anos de experiência
        // Y = salário (em milhares de reais)
        // =========================
        const anosExperiencia = tf.tensor2d([1, 2, 3, 4, 5], [5, 1]);
        const salarioProjetado = tf.tensor2d([30, 36, 42, 48, 54], [5, 1]);

        // =========================
        // 4. TREINAMENTO
        // A IA aprende com os dados
        // =========================
        await modelo.fit(anosExperiencia, salarioProjetado, {
            epochs: 200,
            verbose: 0
        });

        textoStatus.innerText = "Status: IA treinada com sucesso! ✅";

        // =========================
        // 5. PREVISÃO
        // =========================
        const previsao = modelo.predict(
            tf.tensor2d([anosDigitados], [1, 1])
        );

        // Convertendo resultado para número
        const salarioPrevisto = previsao.dataSync()[0];

        // =========================
        // 6. LIMPEZA DE MEMÓRIA
        // =========================
        anosExperiencia.dispose();
        salarioProjetado.dispose();
        previsao.dispose();
        modelo.dispose();

        // =========================
        // 7. EXIBINDO RESULTADO
        // =========================
        const salarioFormatado = (salarioPrevisto * 1000).toLocaleString('pt-BR', {
            style: 'currency',
            currency: 'BRL'
        });
        
        textoResultado.innerText = "💰 Salário Estimado: " + salarioFormatado;

    } catch (erro) {
        textoStatus.innerText = "Status: Erro ao treinar a IA! ❌";
        textoResultado.innerText = "Erro: " + erro.message;
        console.error("Erro na previsão:", erro);
    }
}

/**
 * Event listener para permitir Enter na caixa de entrada
 */
document.addEventListener('DOMContentLoaded', function() {
    const inputAnos = document.getElementById("anosExperiencia");
    if (inputAnos) {
        inputAnos.addEventListener('keypress', function(event) {
            if (event.key === 'Enter') {
                treinarEPrever();
            }
        });
    }
});
