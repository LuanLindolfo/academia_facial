import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

void main() => runApp(const AcademiaFacialApp());

class AcademiaFacialApp extends StatelessWidget {
  const AcademiaFacialApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Academia Facial',
      theme: ThemeData(
        colorSchemeSeed: Colors.indigo,
        useMaterial3: true,
      ),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  int _aba = 0;
  // Troque pelo IP local do servidor (ex.: http://192.168.1.10:8000) ou URL HTTPS
  String _baseUrl = 'http://192.168.0.100:8000';

  void _configurarServidor() async {
    final ctrl = TextEditingController(text: _baseUrl);
    final novo = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Endereço da API'),
        content: TextField(
          controller: ctrl,
          decoration: const InputDecoration(hintText: 'http://192.168.0.100:8000'),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancelar')),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, ctrl.text.trim()),
            child: const Text('Salvar'),
          ),
        ],
      ),
    );
    ctrl.dispose();
    if (novo != null && novo.isNotEmpty) {
      setState(() => _baseUrl = novo.replaceAll(RegExp(r'/$'), ''));
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text(_aba == 0 ? 'Controle de Entrada' : 'Alunos Cadastrados'),
        actions: [
          IconButton(
            icon: const Icon(Icons.settings),
            tooltip: 'Configurar servidor',
            onPressed: _configurarServidor,
          ),
        ],
      ),
      body: _aba == 0
          ? VerificarPage(baseUrl: _baseUrl)
          : AlunosPage(baseUrl: _baseUrl),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _aba,
        onDestinationSelected: (i) => setState(() => _aba = i),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.face_retouching_natural), label: 'Entrada'),
          NavigationDestination(icon: Icon(Icons.people), label: 'Alunos'),
        ],
      ),
    );
  }
}

class VerificarPage extends StatefulWidget {
  final String baseUrl;
  const VerificarPage({super.key, required this.baseUrl});

  @override
  State<VerificarPage> createState() => _VerificarPageState();
}

class _VerificarPageState extends State<VerificarPage> {
  final _picker = ImagePicker();
  File? _foto;
  bool _carregando = false;
  Map<String, dynamic>? _resultado;
  String? _erro;

  Future<void> _capturarEVerificar(ImageSource origem) async {
    final xfile = await _picker.pickImage(source: origem, imageQuality: 90, maxWidth: 1280);
    if (xfile == null) return;

    setState(() {
      _foto = File(xfile.path);
      _carregando = true;
      _resultado = null;
      _erro = null;
    });

    try {
      final req = http.MultipartRequest('POST', Uri.parse('${widget.baseUrl}/verificar'));
      req.files.add(await http.MultipartFile.fromPath('foto', xfile.path));
      final streamed = await req.send();
      final res = await http.Response.fromStream(streamed);
      final body = jsonDecode(utf8.decode(res.bodyBytes));

      if (res.statusCode == 200) {
        setState(() => _resultado = body as Map<String, dynamic>);
      } else {
        setState(() => _erro = body['detail']?.toString() ?? 'Erro HTTP ${res.statusCode}');
      }
    } catch (e) {
      setState(() => _erro = 'Falha de conexão com o servidor: $e');
    } finally {
      setState(() => _carregando = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final autorizado = _resultado?['autorizado'] == true;
    return Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        children: [
          Expanded(
            child: Center(
              child: _foto == null
                  ? const Text('Tire uma foto ou anexe uma imagem para validar a entrada.')
                  : ClipRRect(
                      borderRadius: BorderRadius.circular(16),
                      child: Image.file(_foto!, fit: BoxFit.contain),
                    ),
            ),
          ),
          const SizedBox(height: 16),
          if (_carregando) const CircularProgressIndicator(),
          if (_erro != null)
            Card(
              color: Colors.orange.shade100,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Text(_erro!, style: const TextStyle(fontWeight: FontWeight.w600)),
              ),
            ),
          if (_resultado != null)
            Card(
              color: autorizado ? Colors.green.shade100 : Colors.red.shade100,
              child: ListTile(
                leading: Icon(
                  autorizado ? Icons.check_circle : Icons.cancel,
                  color: autorizado ? Colors.green.shade800 : Colors.red.shade800,
                  size: 40,
                ),
                title: Text(
                  autorizado ? _resultado!['nome'] : 'Acesso Negado',
                  style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 18),
                ),
                subtitle: Text(
                  '${_resultado!['mensagem']}  |  Confiança: '
                  '${((_resultado!['confianca'] ?? 0) * 100).toStringAsFixed(1)}%',
                ),
              ),
            ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: _carregando ? null : () => _capturarEVerificar(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Câmera'),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: _carregando ? null : () => _capturarEVerificar(ImageSource.gallery),
                  icon: const Icon(Icons.attach_file),
                  label: const Text('Anexar'),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class AlunosPage extends StatefulWidget {
  final String baseUrl;
  const AlunosPage({super.key, required this.baseUrl});

  @override
  State<AlunosPage> createState() => _AlunosPageState();
}

class _AlunosPageState extends State<AlunosPage> {
  List<dynamic> _alunos = [];
  bool _carregando = false;

  @override
  void initState() {
    super.initState();
    _carregar();
  }

  Future<void> _carregar() async {
    setState(() => _carregando = true);
    try {
      final res = await http.get(Uri.parse('${widget.baseUrl}/alunos'));
      if (res.statusCode == 200) {
        setState(() => _alunos = jsonDecode(utf8.decode(res.bodyBytes)) as List<dynamic>);
      }
    } finally {
      setState(() => _carregando = false);
    }
  }

  Future<void> _remover(int id) async {
    final res = await http.delete(Uri.parse('${widget.baseUrl}/alunos/$id'));
    if (res.statusCode == 200) _carregar();
  }

  Future<void> _abrirCadastro() async {
    final cadastrou = await showDialog<bool>(
      context: context,
      builder: (_) => CadastroDialog(baseUrl: widget.baseUrl),
    );
    if (cadastrou == true) _carregar();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _abrirCadastro,
        icon: const Icon(Icons.person_add),
        label: const Text('Novo aluno'),
      ),
      body: _carregando
          ? const Center(child: CircularProgressIndicator())
          : RefreshIndicator(
              onRefresh: _carregar,
              child: ListView.builder(
                itemCount: _alunos.length,
                itemBuilder: (_, i) {
                  final a = _alunos[i] as Map<String, dynamic>;
                  return ListTile(
                    leading: const CircleAvatar(child: Icon(Icons.person)),
                    title: Text(a['nome']),
                    subtitle: Text('Matrícula: ${a['matricula']} • ${a['total_fotos']} foto(s)'),
                    trailing: IconButton(
                      icon: const Icon(Icons.delete_outline, color: Colors.red),
                      onPressed: () => _remover(a['id'] as int),
                    ),
                  );
                },
              ),
            ),
    );
  }
}

class CadastroDialog extends StatefulWidget {
  final String baseUrl;
  const CadastroDialog({super.key, required this.baseUrl});

  @override
  State<CadastroDialog> createState() => _CadastroDialogState();
}

class _CadastroDialogState extends State<CadastroDialog> {
  final _nomeCtrl = TextEditingController();
  final _matriculaCtrl = TextEditingController();
  final _picker = ImagePicker();
  final List<XFile> _fotos = [];
  bool _enviando = false;
  String? _erro;

  @override
  void dispose() {
    _nomeCtrl.dispose();
    _matriculaCtrl.dispose();
    super.dispose();
  }

  Future<void> _anexarFotos() async {
    final selecionadas = await _picker.pickMultiImage(imageQuality: 90, maxWidth: 1280);
    if (selecionadas.isNotEmpty) setState(() => _fotos.addAll(selecionadas));
  }

  Future<void> _tirarFoto() async {
    final foto = await _picker.pickImage(source: ImageSource.camera, imageQuality: 90, maxWidth: 1280);
    if (foto != null) setState(() => _fotos.add(foto));
  }

  Future<void> _salvar() async {
    if (_nomeCtrl.text.trim().isEmpty || _matriculaCtrl.text.trim().isEmpty || _fotos.isEmpty) {
      setState(() => _erro = 'Preencha nome, matrícula e adicione ao menos uma foto.');
      return;
    }

    setState(() {
      _enviando = true;
      _erro = null;
    });

    try {
      final req = http.MultipartRequest('POST', Uri.parse('${widget.baseUrl}/alunos'));
      req.fields['nome'] = _nomeCtrl.text.trim();
      req.fields['matricula'] = _matriculaCtrl.text.trim();
      for (final f in _fotos) {
        req.files.add(await http.MultipartFile.fromPath('fotos', f.path));
      }

      final streamed = await req.send();
      final res = await http.Response.fromStream(streamed);
      final body = jsonDecode(utf8.decode(res.bodyBytes));

      if (res.statusCode == 201) {
        if (mounted) Navigator.pop(context, true);
      } else {
        setState(() => _erro = body['detail']?.toString() ?? 'Erro HTTP ${res.statusCode}');
      }
    } catch (e) {
      setState(() => _erro = 'Erro de conexão: $e');
    } finally {
      setState(() => _enviando = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Cadastrar Aluno'),
      content: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TextField(controller: _nomeCtrl, decoration: const InputDecoration(labelText: 'Nome')),
            TextField(
              controller: _matriculaCtrl,
              decoration: const InputDecoration(labelText: 'Matrícula'),
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: 8,
              children: [
                OutlinedButton.icon(
                  onPressed: _tirarFoto,
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Foto'),
                ),
                OutlinedButton.icon(
                  onPressed: _anexarFotos,
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Anexar'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text('${_fotos.length} foto(s) selecionada(s) (ideal: 3 a 5)'),
            if (_erro != null) ...[
              const SizedBox(height: 8),
              Text(_erro!, style: const TextStyle(color: Colors.red)),
            ],
          ],
        ),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context, false), child: const Text('Cancelar')),
        FilledButton(
          onPressed: _enviando ? null : _salvar,
          child: _enviando ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator()) : const Text('Salvar'),
        ),
      ],
    );
  }
}
