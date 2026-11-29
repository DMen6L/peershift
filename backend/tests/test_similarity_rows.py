"""Row-only MPI scoring preserves the full reference and avoids discarded work."""
import pytest

torch=pytest.importorskip('torch')
from peershift.learning import similarities, similarity_row


@pytest.mark.parametrize('metric',['flat_l2','sum_tensor_l2'])
def test_rows_are_exactly_the_reference_matrix(metric,monkeypatch):
    # Tensor names deliberately retain nonalphabetical registration order.
    states=[{'z':torch.tensor([float(i),float(i*i)]), 'a':torch.tensor([float(3-i)])}
            for i in range(4)]
    expected=similarities(states,metric)
    original=torch.linalg.vector_norm
    calls=[]
    def norm(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(torch.linalg,'vector_norm',norm)
    for client in range(4):
        calls.clear()
        assert similarity_row(states,client,metric)==expected[client]
        # Four candidates, once each; sum_tensor_l2 measures two tensors each.
        assert len(calls)==4*(2 if metric=='sum_tensor_l2' else 1)
    assert similarities(iter(states),metric)==expected


@pytest.mark.parametrize('client',[True,-1,2,1.5])
def test_row_rejects_invalid_client(client):
    with pytest.raises(ValueError,match='Invalid client ID'):
        similarity_row([{'x':torch.ones(1)},{'x':torch.zeros(1)}],client)


def test_row_retains_snapshot_validation_for_every_candidate():
    own={'x':torch.ones(2)}
    bad={'x':torch.tensor([float('nan'),0.])}
    with pytest.raises(ValueError,match='Unsupported or incompatible tensor'):
        similarity_row([own,bad],0,'sum_tensor_l2')
