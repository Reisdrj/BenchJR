import os
from logging import getLogger

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, log_loss


# ============================================================
# NEGATIVE SAMPLING (núcleo único, usado por Evaluator.negative_sample
# e por main.py, para eliminar a duplicação de lógica entre os dois
# pontos do código — ver item 2.7 da revisão).
# ============================================================
def sample_negatives_for_group(
    grouped_positive_ids,
    all_candidate_ids,
    known_positive_ids_by_group=None,
    negative_ratio=1,
    rng=None,
):
    """
    Núcleo único de negative sampling, compartilhado entre
    Evaluator.negative_sample (usado internamente com tensores)
    e o pipeline de main.py (usado com tokens de arquivo).

    Args:
        grouped_positive_ids (dict): chave -> conjunto de ids
            positivos *do split de teste* para aquela chave
            (ex.: geek_id -> {job_ids positivos no teste}).
        all_candidate_ids (iterable): universo de ids candidatos
            a negativo (ex.: todos os job_ids existentes).
        known_positive_ids_by_group (dict, opcional): chave -> conjunto
            de ids positivos conhecidos em QUALQUER split (treino +
            valid + teste) para aquela chave. Usado para excluir do
            sorteio de negativos itens que o modelo viu como positivos
            em outro split, evitando penalizar injustamente um modelo
            que aprendeu corretamente esse par (ver item 2.2 da
            revisão). Se None, apenas os positivos de teste
            (grouped_positive_ids) são excluídos.
        negative_ratio (int): quantos negativos sortear por positivo.
        rng (np.random.Generator, opcional): gerador de números
            aleatórios. Se None, cria um com seed padrão do numpy.

    Returns:
        dict: chave -> lista de ids negativos sorteados.
    """

    if rng is None:
        rng = np.random.default_rng()

    all_candidate_ids = np.asarray(list(all_candidate_ids))

    negatives_by_group = {}

    for key, positive_ids in grouped_positive_ids.items():

        positive_ids = set(positive_ids)

        # União dos positivos de teste com os positivos conhecidos
        # em outros splits (treino/valid), para excluir do sorteio.
        excluded_ids = set(positive_ids)

        if known_positive_ids_by_group is not None:
            excluded_ids |= set(
                known_positive_ids_by_group.get(key, set())
            )

        candidate_negatives = np.array([
            cid
            for cid in all_candidate_ids
            if cid not in excluded_ids
        ])

        if len(candidate_negatives) == 0:
            negatives_by_group[key] = np.array([])
            continue

        n_negative = min(
            len(positive_ids) * negative_ratio,
            len(candidate_negatives)
        )

        negatives_by_group[key] = rng.choice(
            candidate_negatives,
            size=n_negative,
            replace=False
        )

    return negatives_by_group


class Evaluator:

    def __init__(self, config):
        self.logger = getLogger()

        self.metric2func = {
            'ndcg': self._calcu_nDCG,
            'map': self._calcu_MAP,
            'p': self._calcu_Precision,
            'r': self._calcu_Recall,
            'auc': roc_auc_score,
            'logloss': log_loss,
        }

        try:
            self.metrics_output_file = config['metrics_output_file'] or "evaluation_results.txt"
        except KeyError:
            self.metrics_output_file = 'evaluation_results.txt'

        self.topk = config['topk']
        self.maxtopk = max(self.topk)

        self.precision = config['metric_decimal_place']

        # Métricas utilizadas
        self.metrics = ['r@5', 'p@5', 'ndcg@5', 'mrr']

        # Discount factors
        self.base = []
        self.idcg = []

        for i in range(self.maxtopk):
            self.base.append(np.log(2) / np.log(i + 2))

            if i > 0:
                self.idcg.append(
                    self.base[i] + self.idcg[i - 1]
                )
            else:
                self.idcg.append(self.base[i])

    # ============================================================
    # NEGATIVE SAMPLING
    # ============================================================
    @staticmethod
    def negative_sample(
        test_dataset,
        n_users,
        n_jobs,
        direction="user",
        negative_ratio=1,
        random_state=42,
        known_positive_geek2jobs=None,
        known_positive_job2geeks=None,
    ):
            """
            Gera negativos para avaliação.

            direction="user":
                cada geek possui seus positivos e são sorteados jobs negativos.

            direction="job":
                cada job possui seus positivos e são sorteados geeks negativos.

            known_positive_geek2jobs / known_positive_job2geeks (opcional):
                dicionários com os positivos conhecidos em QUALQUER split
                (treino + valid + teste), usados para excluir do sorteio
                de negativos itens que o modelo já viu como positivos em
                outro split que não o de teste (ver item 2.2 da revisão:
                sem isso, um par positivo-no-treino pode ser rotulado
                negativo-no-teste só por não estar registrado nesse
                split, penalizando injustamente o modelo).

            Retorna um DataFrame com:
                geek_id
                job_id
                label
            """

            rng = np.random.default_rng(random_state)

            samples = []

            geek_ids = test_dataset.geek_ids.cpu().numpy()
            job_ids = test_dataset.job_ids.cpu().numpy()
            labels = test_dataset.labels.cpu().numpy()

            # Mantemos somente interações positivas do teste
            positive_mask = labels == 1

            geek_ids = geek_ids[positive_mask]
            job_ids = job_ids[positive_mask]

            if direction == "user":

                # geek -> jobs
                grouped = {}

                for geek_id, job_id in zip(geek_ids, job_ids):
                    geek_id = int(geek_id)
                    job_id = int(job_id)

                    if geek_id not in grouped:
                        grouped[geek_id] = set()

                    grouped[geek_id].add(job_id)

                all_jobs = np.arange(1, n_jobs)

                negatives_by_geek = sample_negatives_for_group(
                    grouped_positive_ids=grouped,
                    all_candidate_ids=all_jobs,
                    known_positive_ids_by_group=known_positive_geek2jobs,
                    negative_ratio=negative_ratio,
                    rng=rng,
                )

                for geek_id, positive_jobs in grouped.items():

                    # positivos
                    for job_id in positive_jobs:
                        samples.append({
                            "geek_id": geek_id,
                            "job_id": int(job_id),
                            "label": 1
                        })

                    # negativos
                    for job_id in negatives_by_geek.get(geek_id, []):
                        samples.append({
                            "geek_id": geek_id,
                            "job_id": int(job_id),
                            "label": 0
                        }
                        )

            elif direction == "job":

                # job -> geeks
                grouped = {}

                for geek_id, job_id in zip(geek_ids, job_ids):
                    geek_id = int(geek_id)
                    job_id = int(job_id)

                    if job_id not in grouped:
                        grouped[job_id] = set()

                    grouped[job_id].add(geek_id)

                all_geeks = np.arange(1, n_users)

                negatives_by_job = sample_negatives_for_group(
                    grouped_positive_ids=grouped,
                    all_candidate_ids=all_geeks,
                    known_positive_ids_by_group=known_positive_job2geeks,
                    negative_ratio=negative_ratio,
                    rng=rng,
                )

                for job_id, positive_geeks in grouped.items():

                    # positivos
                    for geek_id in positive_geeks:
                        samples.append({
                            "geek_id": int(geek_id),
                            "job_id": job_id,
                            "label": 1
                        })

                    # negativos
                    for geek_id in negatives_by_job.get(job_id, []):
                        samples.append({
                            "geek_id": int(geek_id),
                            "job_id": job_id,
                            "label": 0
                        })

            else:
                raise ValueError(
                    f"direction deve ser 'user' ou 'job', recebido: {direction}"
                )

            return pd.DataFrame(samples)

    # ============================================================
    # COLLECT
    # ============================================================

    def collect(self, interaction, scores, reverse=False):
        uid2topk = {}
        scores = scores.detach().cpu()
        if scores.ndim == 0:
            scores = scores.unsqueeze(0)
        scores = scores.numpy()

        labels = interaction['label'].detach().cpu().numpy()
        actor = 'job_id' if reverse else 'geek_id'
        # item_actor é o "outro lado" do par: quando agrupamos por
        # geek_id (actor), o item recomendado é o job_id, e vice-versa.
        # Guardamos esse id junto de cada entrada para permitir, depois,
        # comparar recomendação do modelo vs. ground truth de forma
        # legível (ver export_recommendations_vs_ground_truth).
        item_actor = 'geek_id' if reverse else 'job_id'
        user_ids = interaction[actor].detach().cpu().numpy()
        item_ids = interaction[item_actor].detach().cpu().numpy()

        # ── DIAGNÓSTICO (só uma vez) ─────────────────────────────
        if not hasattr(self, '_diag_printed'):
            self.logger.info(
                f"[DIAG collect] scores.shape={scores.shape} | "
                f"labels.shape={labels.shape} | "
                f"user_ids.shape={user_ids.shape} | "
                f"actor='{actor}' | "
                f"interaction.keys()={list(interaction.keys())}"
            )
            self._diag_printed = True
        # ─────────────────────────────────────────────────────────

        # Índice de desempate GLOBAL e monotônico, usado como critério
        # de desempate neutro em _sort_uid2topk no lugar do label (ver
        # item 2.5 da revisão). Precisa ser global — não reiniciar por
        # usuário nem por chamada de collect() — porque collect() é
        # chamado uma vez POR BATCH (Trainer.evaluate chama
        # evaluator.collect() dentro do loop de batches), e o mesmo
        # usuário pode legitimamente aparecer em mais de um batch. Um
        # contador que reiniciasse do zero a cada batch faria pares de
        # batches diferentes colidirem no mesmo índice de desempate,
        # reintroduzindo viés na ordenação em caso de empate de score
        # (bug encontrado e corrigido nesta revisão).
        if not hasattr(self, '_global_tiebreak_counter'):
            self._global_tiebreak_counter = 0

        for i, uid in enumerate(user_ids):
            if uid not in uid2topk:
                uid2topk[uid] = []
            insertion_idx = self._global_tiebreak_counter
            self._global_tiebreak_counter += 1
            uid2topk[uid].append(
                (scores[i], insertion_idx, labels[i], int(item_ids[i]))
            )

        return uid2topk

    # ============================================================
    # EVALUATE
    # ============================================================

    def evaluate(self, uid2topk_list, group='all'):

        # ── DIAGNÓSTICO ──────────────────────────────────────────
        total_entries = sum(len(v) for d in uid2topk_list for v in d.values())
        total_users_raw = sum(len(d) for d in uid2topk_list)
        self.logger.info(f"[DIAG] batches coletados : {len(uid2topk_list)}")
        self.logger.info(f"[DIAG] dicts não-vazios  : {sum(1 for d in uid2topk_list if d)}")
        self.logger.info(f"[DIAG] usuários (soma)   : {total_users_raw}")
        self.logger.info(f"[DIAG] pares totais      : {total_entries}")
        if uid2topk_list and uid2topk_list[0]:
            first_uid = next(iter(uid2topk_list[0]))
            self.logger.info(f"[DIAG] exemplo uid={first_uid} -> {uid2topk_list[0][first_uid][:3]}")
        # ─────────────────────────────────────────────────────────

        uid2topk = self._merge_uid2topk(uid2topk_list)
        self.logger.info(f"[DIAG] após merge: {len(uid2topk)} usuários")

        uid2topk = self._filter_illegal(
            uid2topk
        )

        uid2topk = self._filter_group(
            uid2topk,
            group
        )

        # Guarda o uid2topk final (já mesclado e filtrado) como estado
        # da instância, para permitir gerar o relatório de recomendação
        # vs. ground truth (export_recommendations_vs_ground_truth)
        # sobre EXATAMENTE os mesmos dados que produziram as métricas
        # abaixo, sem precisar mudar a assinatura pública de evaluate()
        # (que Trainer.evaluate já desempacota como (result, result_str)).
        self._last_uid2topk = uid2topk

        # Nenhum usuário válido
        if not uid2topk:
            self.logger.warning(
                "Nenhum usuário válido para avaliação."
            )

            result = {
                metric: 0.0
                for metric in self.metrics
            }

            self._append_metrics_to_file(
                result,
                group
            )

            return result, self._format_str(result)

        result = {}

        result.update(
            self._calcu_ranking_metrics(
                uid2topk
            )
        )

        result.update(
            self._calcu_cls_metrics(
                uid2topk
            )
        )

        for metric in result:
            result[metric] = round(
                result[metric],
                self.precision
            )

        # Salva os resultados SEM sobrescrever
        self._append_metrics_to_file(
            result,
            group
        )

        return result, self._format_str(result)


    def _append_metrics_to_file(self, result, group='all'):
        """
        Adiciona os resultados da avaliação ao arquivo TXT.

        Cada chamada de evaluate() gera uma nova entrada no arquivo.
        """
        output_path = self.metrics_output_file

        os.makedirs(
            os.path.dirname(output_path) or '.',
            exist_ok=True
        )

        with open(output_path, 'a', encoding='utf-8') as f:
            f.write('=' * 70 + '\n')
            f.write('Evaluation Results\n')
            f.write(f'Group: {group}\n')

            for metric, value in result.items():
                f.write(f'{metric}: {value:.{self.precision}f}\n')

            f.write('\n')

    # ============================================================
    # FORMAT
    # ============================================================

    def _format_str(self, result):

        res = ''

        for metric in self.metrics:

            if metric in result:
                res += '\n\t{}:\t{:.4f}'.format(
                    metric,
                    result[metric]
                )

        return res

    # ============================================================
    # RANKING METRICS
    # ============================================================

    def _calcu_ranking_metrics(self, uid2topk):

        result = {}

        for m in ['ndcg', 'map', 'p', 'r']:

            for k in self.topk:

                metric = f'{m}@{k}'

                if metric in self.metrics:

                    result[metric] = self.metric2func[m](
                        uid2topk,
                        k
                    )

        if 'mrr' in self.metrics:
            result['mrr'] = self._calcu_MRR(
                uid2topk
            )

        return result

    # ============================================================
    # CLASSIFICATION METRICS
    # ============================================================

    def _calcu_cls_metrics(self, uid2topk):

        if not uid2topk:
            return {}

        scores, labels = self._flatten_cls_list(
            uid2topk
        )

        result = {}

        for m in ['auc', 'logloss']:

            if m in self.metrics:

                # AUC/LogLoss exigem as duas classes
                if len(np.unique(labels)) < 2:
                    result[m] = 0.0
                else:
                    result[m] = self.metric2func[m](
                        labels,
                        scores
                    )

        if 'gauc' in self.metrics:
            result['gauc'] = self._calcu_GAUC(
                uid2topk
            )

        return result

    # ============================================================
    # GAUC
    # ============================================================

    def _calcu_GAUC(self, uid2topk):

        weight_sum = 0.0
        auc_sum = 0.0

        for uid, lst in uid2topk.items():

            score_list, _, lb_list, _ = zip(*lst)

            scores = np.asarray(score_list)
            labels = np.asarray(lb_list)

            # GAUC não pode ser calculado se houver
            # apenas uma classe
            if len(np.unique(labels)) < 2:
                continue

            w = len(labels)

            auc = roc_auc_score(
                labels,
                scores
            )

            weight_sum += w
            auc_sum += auc * w

        if weight_sum == 0:
            return 0.0

        return float(
            auc_sum / weight_sum
        )

    # ============================================================
    # NDCG
    # ============================================================

    def _calcu_nDCG(self, uid2topk, k):

        total = 0.0
        valid_users = 0

        for uid in uid2topk:

            ranked_items = uid2topk[uid][:k]

            # Número total de positivos do usuário
            total_positive = sum(
                lb
                for _, _, lb, _ in uid2topk[uid]
            )

            if total_positive <= 0:
                continue

            dcg = 0.0

            for i, (_, _, lb, _) in enumerate(
                ranked_items
            ):
                dcg += (
                    lb * self.base[i]
                )

            # Idealmente, só podemos colocar no máximo
            # k positivos no ranking
            ideal_positive = min(
                int(total_positive),
                k
            )

            idcg = self.idcg[
                ideal_positive - 1
            ]

            if idcg <= 0:
                continue

            total += dcg / idcg
            valid_users += 1

        if valid_users == 0:
            return 0.0

        return total / valid_users

    # ============================================================
    # PRECISION
    # ============================================================

    def _calcu_Precision(self, uid2topk, k):

        total = 0.0
        valid_users = 0

        for uid in uid2topk:

            ranked_items = uid2topk[uid][:k]

            if not ranked_items:
                continue

            relevant = sum(
                lb
                for _, _, lb, _ in ranked_items
            )

            total += (
                relevant / len(ranked_items)
            )

            valid_users += 1

        if valid_users == 0:
            return 0.0

        return total / valid_users

    # ============================================================
    # RECALL
    # ============================================================

    def _calcu_Recall(self, uid2topk, k):

        total = 0.0
        valid_users = 0

        for uid in uid2topk:

            all_items = uid2topk[uid]

            # Total de positivos disponíveis
            total_relevant = sum(
                lb
                for _, _, lb, _ in all_items
            )

            # Evita divisão por zero
            if total_relevant <= 0:
                continue

            topk_relevant = sum(
                lb
                for _, _, lb, _ in all_items[:k]
            )

            total += (
                topk_relevant / total_relevant
            )

            valid_users += 1

        if valid_users == 0:
            return 0.0

        return total / valid_users

    # ============================================================
    # MRR
    # ============================================================

    def _calcu_MRR(self, uid2topk):

        total = 0.0
        valid_users = 0

        for uid in uid2topk:

            found = False

            for i, (_, _, lb, _) in enumerate(
                uid2topk[uid]
            ):

                if lb == 1:

                    total += 1.0 / (i + 1)

                    found = True
                    break

            if found:
                valid_users += 1

        if valid_users == 0:
            return 0.0

        return total / valid_users

    # ============================================================
    # MAP
    # ============================================================

    def _calcu_MAP(self, uid2topk, k):

        total = 0.0
        valid_users = 0

        for uid in uid2topk:

            tp = 0
            ap = 0.0

            total_relevant = sum(
                lb
                for _, _, lb, _ in uid2topk[uid]
            )

            if total_relevant <= 0:
                continue

            for i, (_, _, lb, _) in enumerate(
                uid2topk[uid][:k]
            ):

                if lb == 1:

                    tp += 1

                    ap += (
                        tp / (i + 1)
                    )

            # MAP normalmente usa os positivos
            # recuperáveis até k como denominador
            denominator = min(
                total_relevant,
                k
            )

            if denominator > 0:

                total += (
                    ap / denominator
                )

                valid_users += 1

        if valid_users == 0:
            return 0.0

        return total / valid_users

    # ============================================================
    # MERGE
    # ============================================================

    def _merge_uid2topk(self, uid2topk_list):
        uid2topk = {}

        for single_uid2topk in uid2topk_list:
            for uid, interactions in single_uid2topk.items():

                if uid not in uid2topk:
                    uid2topk[uid] = []

                uid2topk[uid].extend(interactions)

        return self._sort_uid2topk(uid2topk)

    # ============================================================
    # FILTER GROUP
    # ============================================================

    def _filter_group(self, uid2topk, group):

        if group == 'all':
            return uid2topk

        elif group in ['weak', 'skilled']:

            self.logger.info(
                f'Evaluating on [{group}]'
            )

            # Implementar quando geek2weak
            # estiver disponível.
            return uid2topk

        else:

            raise NotImplementedError(
                f'Not support [{group}]'
            )

    # ============================================================
    # FILTER ILLEGAL
    # ============================================================

    def _filter_illegal(self, uid2topk):
        new_uid2topk = {}

        only_positive = 0
        only_negative = 0
        valid = 0

        for uid, lst in uid2topk.items():
            if not lst:
                continue

            labels = [lb for _, _, lb, _ in lst]

            has_positive = any(lb == 1 for lb in labels)
            has_negative = any(lb == 0 for lb in labels)

            if not has_positive:
                only_negative += 1
                continue
            if not has_negative:
                only_positive += 1
                continue

            valid += 1
            new_uid2topk[uid] = lst

        # ── DIAGNÓSTICO ──────────────────────────────────────────
        self.logger.info(
            f"[DIAG] filter_illegal | "
            f"válidos={valid} | "
            f"só_positivo={only_positive} | "
            f"só_negativo={only_negative}"
        )

        # Mostra labels reais de 1 usuário eliminado
        for uid, lst in uid2topk.items():
            if uid not in new_uid2topk:
                labels = [lb for _, _, lb, _ in lst]
                scores = [sc for sc, _, _, _ in lst]
                self.logger.info(
                    f"[DIAG] exemplo eliminado | uid={uid} | "
                    f"labels={labels[:10]} | "
                    f"dtype={type(labels[0])} | "
                    f"scores={[f'{s:.4f}' for s in scores[:5]]}"
                )
                break
        # ─────────────────────────────────────────────────────────

        return new_uid2topk

    # ============================================================
    # SORT
    # ============================================================

    def _sort_uid2topk(self, uid2topk):

        for uid in uid2topk:

            # Ordena por score decrescente. Em caso de empate exato
            # de score, o desempate usa o índice de inserção original
            # (ordem de chegada dos pares) em vez do label — ver item
            # 2.5 da revisão: desempatar por label favorecia
            # sistematicamente os positivos em empates, inflando
            # NDCG/MRR/Precision/Recall de forma não neutra.
            uid2topk[uid].sort(
                key=lambda t: (t[0], -t[1]),
                reverse=True
            )

        return uid2topk

    # ============================================================
    # FLATTEN
    # ============================================================

    def _flatten_cls_list(self, uid2topk):

        scores = []
        labels = []

        for uid, lst in uid2topk.items():

            if not lst:
                continue

            score_list, _, lb_list, _ = zip(*lst)

            scores.append(
                np.asarray(score_list)
            )

            labels.append(
                np.asarray(lb_list)
            )

        if not scores:

            return (
                np.asarray([]),
                np.asarray([])
            )

        scores = np.concatenate(scores)
        labels = np.concatenate(labels)

        assert (
            scores.shape[0] ==
            labels.shape[0]
        )

        return scores, labels

    # ============================================================
    # RECOMENDAÇÃO x GROUND TRUTH
    # ============================================================

    def export_recommendations_vs_ground_truth(
        self,
        uid2topk,
        user_id2token=None,
        item_id2token=None,
        top_k=5,
        output_path=None,
        user_label='geek',
        item_label='job',
    ):
        """
        Gera um relatório legível comparando, para cada usuário, o
        Top-K recomendado pelo modelo (ranking por score, já com o
        desempate neutro aplicado) contra o ground truth (interações
        realmente positivas daquele usuário no conjunto avaliado).

        Isso NÃO recalcula nada em uid2topk — usa exatamente a mesma
        estrutura já ordenada que alimenta as métricas (_calcu_nDCG,
        _calcu_MRR etc.), então o que aparece aqui é consistente por
        construção com os números de Recall@k/Precision@k/NDCG@k
        reportados para o mesmo uid2topk.

        Args:
            uid2topk (dict): uid -> lista de (score, insertion_idx,
                label, item_id), já processada por _merge_uid2topk
                (ordenada) e idealmente já filtrada por
                _filter_illegal/_filter_group — ou seja, o mesmo
                dict passado internamente por evaluate().
            user_id2token (list, opcional): tabela de tradução
                id interno -> token legível para o USUÁRIO (ex.:
                pool.geek_id2token quando user_label='geek', ou
                pool.job_id2token quando user_label='job' — depende
                de qual foi o "actor" agrupador em collect(), isto é,
                do valor de reverse usado naquela chamada). Se None,
                o id interno é usado como está.
            item_id2token (list, opcional): tabela de tradução
                id interno -> token legível para o ITEM recomendado
                (o lado oposto de user_id2token). Se None, o id
                interno é usado como está.
            top_k (int): quantos itens do ranking exibir por usuário.
            output_path (str, opcional): se informado, também grava
                o relatório em CSV nesse caminho, além de retornar o
                DataFrame. Sobrescreve o arquivo se já existir (ao
                contrário de _append_metrics_to_file, este relatório
                não é pensado para acumular histórico entre chamadas
                — cada chamada descreve um uid2topk específico).
            user_label / item_label (str): nomes usados nas colunas
                do relatório (ex.: 'geek'/'job' ou 'job'/'geek',
                dependendo da direção da avaliação), só para deixar
                o CSV legível — não afetam o cálculo.

        Returns:
            pandas.DataFrame com uma linha por (usuário, posição no
            ranking até top_k), com colunas:
                {user_label}_id, rank, {item_label}_id, score,
                is_ground_truth_positive, total_ground_truth_positives
        """

        rows = []

        for uid, ranked_items in uid2topk.items():

            total_positives = sum(
                lb for _, _, lb, _ in ranked_items
            )

            top_items = ranked_items[:top_k]

            user_token = (
                user_id2token[int(uid)]
                if user_id2token is not None
                else int(uid)
            )

            for rank, (score, _, label, item_id) in enumerate(
                top_items, start=1
            ):

                item_token = (
                    item_id2token[int(item_id)]
                    if item_id2token is not None
                    else int(item_id)
                )

                rows.append({
                    f'{user_label}_id': user_token,
                    'rank': rank,
                    f'{item_label}_id': item_token,
                    'score': round(float(score), 6),
                    'is_ground_truth_positive': bool(int(label) == 1),
                    'total_ground_truth_positives': int(total_positives),
                })

        report_df = pd.DataFrame(rows)

        if output_path is not None:

            os.makedirs(
                os.path.dirname(output_path) or '.',
                exist_ok=True
            )

            report_df.to_csv(output_path, index=False, encoding='utf-8')

            self.logger.info(
                "Relatório de recomendações vs. ground truth salvo em %s "
                "(%d usuários, top_k=%d).",
                output_path,
                len(uid2topk),
                top_k,
            )

        return report_df