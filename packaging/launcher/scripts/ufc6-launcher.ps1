#requires -Version 5.1
# UFC 6 launcher for KytyPS5 (EA SPORTS UFC 6, PPSA23566). UFC6-Launcher.cmd starts this.
# A WPF window under Windows PowerShell 5.1: nothing to install, no compiled program. ASCII only.
#
#   ufc6-launcher.ps1                                  the window
#   ufc6-launcher.ps1 -DryRun [-Preset <name>]         print what a start would use; starts and writes nothing
#   ufc6-launcher.ps1 -DryRun -Json                    the same as JSON, for other scripts
#   ufc6-launcher.ps1 -WritePatch [-Preset <name>]     write the title patch file only
#   ufc6-launcher.ps1 -Launch [-Preset <name>]         start the game without the window
#   ufc6-launcher.ps1 -Report                          write the report file and print its path
# With any of them: -EmulatorDir <dir> -GameDir <dir> -Set id=value[,id=value] -ExtraEnv "NAME=VALUE;NAME2=VALUE"
#   -Out <file> (dry run text to a file as well). Without -EmulatorDir / -GameDir the remembered folders are used.
# Settings, the title patch file, logs and reports go into <launcher>\user, or into a folder under
# %LOCALAPPDATA% when the launcher's own folder cannot be written (see ufc6-core.ps1).
# Tests: -SelfTest (the real window, shown off-screen without taking the focus, checked and closed; exit 0 = ok),
#   -Snapshot <folder> (every page rendered to a PNG without showing a window). Neither writes the settings file.
param(
    [switch]$DryRun,
    [switch]$WritePatch,
    [switch]$Launch,
    [switch]$Report,
    [switch]$Json,
    [string]$Preset = '',
    [string]$EmulatorDir = '',
    [string]$GameDir = '',
    [string[]]$Set = @(),
    [string]$ExtraEnv = '',
    [string]$Out = '',
    [string]$ProfileFile = '',
    [string]$SettingsFile = '',
    [switch]$SelfTest,
    [string]$Snapshot = '',
    [int]$SnapshotHeight = 820,
    [int]$CloseAfter = 3
)
$ErrorActionPreference = 'Stop'
$scripts = $PSScriptRoot
$root = Split-Path -Parent $scripts
. (Join-Path $scripts 'ufc6-core.ps1')

$script:State = $null
$script:Plan = $null
$script:ReadOnly = [bool]($SelfTest -or $Snapshot)
$script:ExtraEnvGiven = $PSBoundParameters.ContainsKey('ExtraEnv')
$script:Syncing = $false
$script:Run = $null
$script:Rows = @{}
$script:PresetButtons = @{}
$script:Window = $null
$script:Brushes = @{}
$script:CurrentPage = 'Play'
$script:LastRunText = ''
$script:ShaderNote = ''
$ui = @{}

function Get-StartState {
    $state = Read-State
    if ($EmulatorDir) { $state.EmulatorDir = $EmulatorDir }
    if ($GameDir) { $state.GameDir = $GameDir }
    if ($Preset) { Set-PresetValues $state.Vals (Resolve-Preset $Preset) }
    foreach ($entry in @($Set | ForEach-Object { $_ -split ',' })) {
        if (-not $entry) { continue }
        $name, $value = $entry -split '=', 2
        $switch = Get-Switch $name
        if (-not $switch) { throw "-Set: '$name' is not a switch. Switches: $(($script:Cfg.switches | ForEach-Object { $_.id }) -join ', ')" }
        if (@(Get-SwitchValues $switch) -notcontains $value) { throw "-Set: '$value' is not a value of '$name'. Values: $((Get-SwitchValues $switch) -join ', ')" }
        $state.Vals[$name] = $value
    }
    if ($script:ExtraEnvGiven) { $state.ExtraEnv = $ExtraEnv }
    return $state
}

# ---- Without the window ---------------------------------------------------------------------------------------------

if ($DryRun -or $WritePatch -or $Launch -or $Report) {
    try {
        Initialize-Ufc6Core -Root $root -ProfileFile $ProfileFile -SettingsFile $SettingsFile -Probe:([bool]($WritePatch -or $Launch -or $Report))
        $state = Get-StartState
        if ($Report) {
            $saved = Save-Report $state
            Write-Output $saved.Text
            Write-Output ''
            Write-Output "Report written: $($saved.File)"
            exit 0
        }
        $plan = New-Plan $state
        if ($Launch) {
            if (@($plan.Problems).Count) { Write-Output (Format-Plan $plan 'NOT STARTED: see the problems below.'); exit 2 }
            $run = Start-Emulator $plan 'Launch (command line)'
            Save-State $state
            [Ufc6LauncherNative]::Close($run.Handle)
            Write-Output (Format-Plan $plan 'STARTED.')
            Write-Output ''
            Write-Output $run.PatchNote
            Write-Output "Started: process id $($run.ProcessId)$($run.ProcessNote). Record: $($run.Record)"
            exit 0
        }
        if ($Json) { $text = (ConvertTo-PlanObject $plan | ConvertTo-Json -Depth 6) } else { $text = Format-Plan $plan }
        Write-Output $text
        if ($Out) { [IO.File]::WriteAllText($Out, $text + "`r`n", (New-Object Text.UTF8Encoding($false))) }
        if ($WritePatch) {
            if (@($plan.Problems).Count) { Write-Output ''; Write-Output 'The title patch file was NOT written (see the problems above).'; exit 2 }
            Write-Output ''
            Write-Output (Write-PatchFile $plan)
        }
        if (@($plan.Problems).Count) { exit 2 }
        exit 0
    } catch {
        Write-Output ('ERROR: ' + $_.Exception.Message)
        exit 1
    }
}

# ---- The window -----------------------------------------------------------------------------------------------------

function Show-Fatal([string]$Text) {
    try {
        if ($script:DataDir) {
            $folder = Join-Path $script:DataDir 'logs'
            if (-not (Test-Path -LiteralPath $folder)) { [void](New-Item -ItemType Directory -Path $folder -Force) }
            [IO.File]::WriteAllText((Join-Path $folder 'launcher-error.txt'), $Text, (New-Object Text.UTF8Encoding($false)))
        }
    } catch { }
    Write-Host $Text
    if (-not $script:ReadOnly) {
        try { [void][System.Windows.MessageBox]::Show($Text, 'UFC 6 Launcher') } catch { }
    }
}

$Xaml = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="UFC 6 Launcher (KytyPS5)" Width="1180" Height="820" MinWidth="980" MinHeight="620"
        WindowStartupLocation="CenterScreen" Background="#0B0E14" Foreground="#E9EDF5"
        FontFamily="Segoe UI" FontSize="13.5" UseLayoutRounding="True" SnapsToDevicePixels="True">
  <Window.Resources>
    <Style x:Key="H1" TargetType="TextBlock"><Setter Property="FontSize" Value="21"/><Setter Property="FontWeight" Value="Bold"/><Setter Property="Foreground" Value="#F8FAFC"/></Style>
    <Style x:Key="H2" TargetType="TextBlock"><Setter Property="FontSize" Value="15.5"/><Setter Property="FontWeight" Value="SemiBold"/><Setter Property="Foreground" Value="#F4F7FC"/><Setter Property="Margin" Value="0,0,0,4"/></Style>
    <Style x:Key="Muted" TargetType="TextBlock"><Setter Property="Foreground" Value="#93A0B6"/><Setter Property="TextWrapping" Value="Wrap"/></Style>
    <Style x:Key="Body" TargetType="TextBlock"><Setter Property="TextWrapping" Value="Wrap"/></Style>
    <Style x:Key="Mono" TargetType="TextBlock"><Setter Property="FontFamily" Value="Consolas"/><Setter Property="FontSize" Value="12.5"/><Setter Property="TextWrapping" Value="Wrap"/><Setter Property="Foreground" Value="#C9D3E4"/></Style>
    <Style x:Key="Card" TargetType="Border"><Setter Property="Background" Value="#121722"/><Setter Property="BorderBrush" Value="#1F2738"/><Setter Property="BorderThickness" Value="1"/><Setter Property="CornerRadius" Value="10"/><Setter Property="Padding" Value="18,14"/><Setter Property="Margin" Value="0,0,0,14"/></Style>
    <Style x:Key="ScrollThumb" TargetType="Thumb">
      <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Thumb"><Border CornerRadius="4" Background="#32394A" Margin="2"/></ControlTemplate></Setter.Value></Setter>
    </Style>
    <Style TargetType="ScrollBar">
      <Setter Property="Width" Value="12"/><Setter Property="MinWidth" Value="12"/><Setter Property="Background" Value="Transparent"/>
      <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="ScrollBar">
        <Track x:Name="PART_Track" Orientation="Vertical" IsDirectionReversed="True"><Track.Thumb><Thumb Style="{StaticResource ScrollThumb}"/></Track.Thumb></Track>
      </ControlTemplate></Setter.Value></Setter>
      <Style.Triggers><Trigger Property="Orientation" Value="Horizontal">
        <Setter Property="Width" Value="Auto"/><Setter Property="MinWidth" Value="0"/><Setter Property="Height" Value="12"/><Setter Property="MinHeight" Value="12"/>
        <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="ScrollBar">
          <Track x:Name="PART_Track" Orientation="Horizontal" IsDirectionReversed="False"><Track.Thumb><Thumb Style="{StaticResource ScrollThumb}"/></Track.Thumb></Track>
        </ControlTemplate></Setter.Value></Setter>
      </Trigger></Style.Triggers>
    </Style>
    <Style x:Key="Btn" TargetType="Button">
      <Setter Property="Background" Value="#1E2432"/><Setter Property="BorderBrush" Value="#2E3648"/><Setter Property="BorderThickness" Value="1"/>
      <Setter Property="Foreground" Value="#E9EDF5"/><Setter Property="Padding" Value="14,7"/><Setter Property="Margin" Value="8,0,0,0"/><Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="Button">
        <Border x:Name="Bd" CornerRadius="7" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="{TemplateBinding BorderThickness}" Padding="{TemplateBinding Padding}">
          <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center" RecognizesAccessKey="False"/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#7B89A8"/></Trigger>
          <Trigger Property="IsPressed" Value="True"><Setter TargetName="Bd" Property="Opacity" Value="0.8"/></Trigger>
          <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#FBBF24"/></Trigger>
          <Trigger Property="IsEnabled" Value="False"><Setter Property="Opacity" Value="0.45"/></Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate></Setter.Value></Setter>
    </Style>
    <Style TargetType="Button" BasedOn="{StaticResource Btn}"/>
    <Style x:Key="Accent" TargetType="Button" BasedOn="{StaticResource Btn}">
      <Setter Property="Background" Value="#F59E0B"/><Setter Property="BorderBrush" Value="#F59E0B"/><Setter Property="Foreground" Value="#0B0E14"/><Setter Property="FontWeight" Value="SemiBold"/><Setter Property="Padding" Value="26,7"/>
    </Style>
    <Style x:Key="Nav" TargetType="RadioButton">
      <Setter Property="Foreground" Value="#A8B3C7"/><Setter Property="FontSize" Value="14.5"/><Setter Property="Margin" Value="0,2"/><Setter Property="Cursor" Value="Hand"/><Setter Property="GroupName" Value="Nav"/>
      <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="RadioButton">
        <Border x:Name="Bd" CornerRadius="8" Background="Transparent" Padding="14,9" BorderThickness="1.5" BorderBrush="Transparent">
          <ContentPresenter VerticalAlignment="Center" RecognizesAccessKey="False"/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="Background" Value="#151B28"/></Trigger>
          <Trigger Property="IsChecked" Value="True"><Setter TargetName="Bd" Property="Background" Value="#1D170E"/><Setter TargetName="Bd" Property="BorderBrush" Value="#5C4114"/><Setter Property="Foreground" Value="#FFFFFF"/></Trigger>
          <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#FBBF24"/></Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate></Setter.Value></Setter>
    </Style>
    <Style x:Key="Seg" TargetType="RadioButton">
      <Setter Property="Foreground" Value="#B9C4D8"/><Setter Property="Margin" Value="0,0,6,4"/><Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="RadioButton">
        <Border x:Name="Bd" CornerRadius="6" Background="#171C28" Padding="12,5" BorderThickness="1.5" BorderBrush="#2A3244">
          <ContentPresenter VerticalAlignment="Center" RecognizesAccessKey="False"/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#56627E"/></Trigger>
          <Trigger Property="IsChecked" Value="True"><Setter TargetName="Bd" Property="Background" Value="#2A2110"/><Setter TargetName="Bd" Property="BorderBrush" Value="#F59E0B"/><Setter Property="Foreground" Value="#FFFFFF"/></Trigger>
          <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#FBBF24"/></Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate></Setter.Value></Setter>
    </Style>
    <Style x:Key="PresetCard" TargetType="RadioButton">
      <Setter Property="Foreground" Value="#E9EDF5"/><Setter Property="Margin" Value="0,0,10,0"/><Setter Property="Cursor" Value="Hand"/><Setter Property="GroupName" Value="Preset"/>
      <Setter Property="Template"><Setter.Value><ControlTemplate TargetType="RadioButton">
        <Border x:Name="Bd" CornerRadius="10" Background="#171C28" Padding="14,11" BorderThickness="1.5" BorderBrush="#2A3244">
          <ContentPresenter RecognizesAccessKey="False"/>
        </Border>
        <ControlTemplate.Triggers>
          <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#56627E"/></Trigger>
          <Trigger Property="IsChecked" Value="True"><Setter TargetName="Bd" Property="Background" Value="#1F190D"/><Setter TargetName="Bd" Property="BorderBrush" Value="#F59E0B"/></Trigger>
          <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Bd" Property="BorderBrush" Value="#FBBF24"/></Trigger>
        </ControlTemplate.Triggers>
      </ControlTemplate></Setter.Value></Setter>
    </Style>
    <Style TargetType="TextBox">
      <Setter Property="Background" Value="#0E121B"/><Setter Property="Foreground" Value="#E9EDF5"/><Setter Property="BorderBrush" Value="#2E3648"/>
      <Setter Property="CaretBrush" Value="#FFFFFF"/><Setter Property="Padding" Value="6,5"/><Setter Property="SelectionBrush" Value="#F59E0B"/>
    </Style>
    <Style x:Key="Output" TargetType="TextBox" BasedOn="{StaticResource {x:Type TextBox}}">
      <Setter Property="FontFamily" Value="Consolas"/><Setter Property="FontSize" Value="12.5"/><Setter Property="IsReadOnly" Value="True"/>
      <Setter Property="TextWrapping" Value="Wrap"/><Setter Property="VerticalScrollBarVisibility" Value="Auto"/><Setter Property="AcceptsReturn" Value="True"/>
    </Style>
    <Style TargetType="ToolTip">
      <Setter Property="Background" Value="#1B2130"/><Setter Property="Foreground" Value="#E9EDF5"/><Setter Property="BorderBrush" Value="#3A455C"/><Setter Property="Padding" Value="10,8"/>
    </Style>
  </Window.Resources>
  <Grid x:Name="Root" Background="#0B0E14">
    <Grid.ColumnDefinitions><ColumnDefinition Width="196"/><ColumnDefinition Width="*"/></Grid.ColumnDefinitions>
    <Grid.RowDefinitions><RowDefinition Height="*"/><RowDefinition Height="Auto"/></Grid.RowDefinitions>
    <Border Grid.RowSpan="2" Background="#0E121B" BorderBrush="#1F2738" BorderThickness="0,0,1,0">
      <DockPanel>
        <StackPanel DockPanel.Dock="Top" Margin="20,20,16,16">
          <TextBlock Text="UFC 6" Style="{StaticResource H1}" FontSize="26"/>
          <TextBlock Text="KytyPS5 launcher" Style="{StaticResource Muted}"/>
        </StackPanel>
        <TextBlock x:Name="BuildNote" DockPanel.Dock="Bottom" Style="{StaticResource Muted}" FontSize="11.5" Margin="20,0,14,16"/>
        <StackPanel Margin="10,4,10,0">
          <RadioButton x:Name="NavPlay" Content="Play" Tag="Play" Style="{StaticResource Nav}" IsChecked="True"/>
          <RadioButton x:Name="NavSettings" Content="Settings" Tag="Settings" Style="{StaticResource Nav}"/>
          <RadioButton x:Name="NavAdvanced" Content="Advanced" Tag="Advanced" Style="{StaticResource Nav}"/>
          <RadioButton x:Name="NavShaders" Content="Shaders" Tag="Shaders" Style="{StaticResource Nav}"/>
          <RadioButton x:Name="NavDryRun" Content="Dry run" Tag="DryRun" Style="{StaticResource Nav}"/>
          <RadioButton x:Name="NavReport" Content="Report" Tag="Report" Style="{StaticResource Nav}"/>
        </StackPanel>
      </DockPanel>
    </Border>
    <Grid Grid.Column="1">
      <ScrollViewer x:Name="PagePlay" VerticalScrollBarVisibility="Auto"><StackPanel x:Name="PlayHost" Margin="26,20,22,10"/></ScrollViewer>
      <ScrollViewer x:Name="PageSettings" VerticalScrollBarVisibility="Auto" Visibility="Collapsed"><StackPanel x:Name="SettingsHost" Margin="26,20,22,10"/></ScrollViewer>
      <ScrollViewer x:Name="PageAdvanced" VerticalScrollBarVisibility="Auto" Visibility="Collapsed"><StackPanel x:Name="AdvancedHost" Margin="26,20,22,10"/></ScrollViewer>
      <ScrollViewer x:Name="PageShaders" VerticalScrollBarVisibility="Auto" Visibility="Collapsed"><StackPanel x:Name="ShadersHost" Margin="26,20,22,10"/></ScrollViewer>
      <DockPanel x:Name="PageDryRun" Visibility="Collapsed" Margin="26,20,22,10">
        <TextBlock DockPanel.Dock="Top" Text="Dry run" Style="{StaticResource H1}"/>
        <TextBlock DockPanel.Dock="Top" Style="{StaticResource Muted}" Margin="0,2,0,10" Text="What Launch would use: command line, working directory, environment, title patch mods and the state of the shader store. Nothing is started and nothing is written."/>
        <StackPanel DockPanel.Dock="Bottom" Orientation="Horizontal" HorizontalAlignment="Right" Margin="0,10,0,4">
          <Button x:Name="DryCopyBtn" Content="Copy"/>
          <Button x:Name="DrySaveBtn" Content="Save to a file"/>
          <Button x:Name="DryAgainBtn" Content="Run again"/>
        </StackPanel>
        <TextBox x:Name="DryText" Style="{StaticResource Output}"/>
      </DockPanel>
      <DockPanel x:Name="PageReport" Visibility="Collapsed" Margin="26,20,22,10">
        <TextBlock DockPanel.Dock="Top" Text="Report" Style="{StaticResource H1}"/>
        <TextBlock DockPanel.Dock="Top" Style="{StaticResource Muted}" Margin="0,2,0,10" Text="Versions, settings, cache state and the end of the last console log in one text file in the launcher's reports folder. Nothing is uploaded anywhere. The file names your folders: read it before you share it."/>
        <StackPanel DockPanel.Dock="Bottom" Orientation="Horizontal" HorizontalAlignment="Right" Margin="0,10,0,4">
          <Button x:Name="ReportCopyBtn" Content="Copy"/>
          <Button x:Name="ReportFolderBtn" Content="Open reports folder"/>
          <Button x:Name="ReportMakeBtn" Content="Create report" Style="{StaticResource Accent}"/>
        </StackPanel>
        <TextBox x:Name="ReportText" Style="{StaticResource Output}"/>
      </DockPanel>
    </Grid>
    <Border Grid.Column="1" Grid.Row="1" Background="#0E121B" BorderBrush="#1F2738" BorderThickness="0,1,0,0">
      <DockPanel Margin="26,11,22,11">
        <StackPanel DockPanel.Dock="Right" Orientation="Horizontal" VerticalAlignment="Center">
          <Button x:Name="LogsBtn" Content="Open logs folder"/>
          <Button x:Name="DryBtn" Content="Dry run"/>
          <Button x:Name="LaunchBtn" Content="Launch" Style="{StaticResource Accent}"/>
        </StackPanel>
        <TextBlock x:Name="StatusText" Style="{StaticResource Muted}" VerticalAlignment="Center" MaxHeight="54" TextTrimming="CharacterEllipsis"/>
      </DockPanel>
    </Border>
  </Grid>
</Window>
'@

# ---- Building blocks ------------------------------------------------------------------------------------------------

function Get-Brush([string]$Hex) {
    if (-not $script:Brushes.ContainsKey($Hex)) {
        $brush = (New-Object Windows.Media.BrushConverter).ConvertFromString($Hex)
        $brush.Freeze()
        $script:Brushes[$Hex] = $brush
    }
    return $script:Brushes[$Hex]
}

function New-Text([string]$Text, [string]$Style = 'Body') {
    $block = New-Object Windows.Controls.TextBlock
    $block.Text = $Text
    $block.Style = $script:Window.FindResource($Style)
    return $block
}

function New-Card([string]$Title, [string]$Note = '') {
    $border = New-Object Windows.Controls.Border
    $border.Style = $script:Window.FindResource('Card')
    $panel = New-Object Windows.Controls.StackPanel
    $border.Child = $panel
    if ($Title) { [void]$panel.Children.Add((New-Text $Title 'H2')) }
    if ($Note) { [void]$panel.Children.Add((New-Text $Note 'Muted')) }
    return @{ Border = $border; Panel = $panel }
}

function New-Pill {
    $border = New-Object Windows.Controls.Border
    $border.CornerRadius = New-Object Windows.CornerRadius(5)
    $border.Padding = New-Object Windows.Thickness(7, 2, 7, 2)
    $border.Margin = New-Object Windows.Thickness(8, 0, 0, 0)
    $border.VerticalAlignment = [Windows.VerticalAlignment]::Center
    $text = New-Object Windows.Controls.TextBlock
    $text.FontSize = 11
    $text.FontWeight = [Windows.FontWeights]::Bold
    $border.Child = $text
    return @{ Border = $border; Text = $text }
}

function Set-Pill($Pill, [string]$Marker) {
    $label = Get-MarkerText $Marker
    if (-not $label) { $Pill.Border.Visibility = [Windows.Visibility]::Hidden; return }
    $colors = @{ title = @('#1D2434', '#B9C4D8'); exact = @('#112E22', '#6EE7B7'); picture = @('#362811', '#FCD34D')
                 flow = @('#14283D', '#7CC4FF'); unproven = @('#3A1620', '#FF9A9A') }
    $pair = $colors[$Marker]
    if (-not $pair) { $pair = $colors['title'] }
    $Pill.Border.Visibility = [Windows.Visibility]::Visible
    $Pill.Border.Background = Get-Brush $pair[0]
    $Pill.Text.Foreground = Get-Brush $pair[1]
    $Pill.Text.Text = $label
}

function Set-Tip($Element, [string]$Text) {
    if (-not $Text) { return }
    $block = New-Object Windows.Controls.TextBlock
    $block.Text = $Text
    $block.TextWrapping = [Windows.TextWrapping]::Wrap
    $block.MaxWidth = 470
    $tip = New-Object Windows.Controls.ToolTip
    $tip.Content = $block
    $Element.ToolTip = $tip
    [Windows.Controls.ToolTipService]::SetShowDuration($Element, 40000)
}

function Set-Status([string]$Text, [string]$Kind = '') {
    if (-not $ui.StatusText) { return }
    $ui.StatusText.Text = $Text
    $color = '#93A0B6'
    if ($Kind -eq 'ok') { $color = '#6EE7B7' } elseif ($Kind -eq 'warn') { $color = '#FCD34D' } elseif ($Kind -eq 'bad') { $color = '#FF9A9A' }
    $ui.StatusText.Foreground = Get-Brush $color
    Set-Tip $ui.StatusText $Text
}

# Runs the body of an event handler; an error goes to the status line instead of ending the window.
function Invoke-Handler([scriptblock]$Action) {
    try { & $Action } catch { Set-Status ('Error: ' + $_.Exception.Message) 'bad' }
}

function Save-StateIfAllowed {
    if ($script:ReadOnly) { return }
    try { Save-State $script:State } catch { Set-Status ('The settings file could not be written: ' + $_.Exception.Message) 'bad' }
}

function New-Grid([string[]]$Columns) {
    $grid = New-Object Windows.Controls.Grid
    foreach ($width in $Columns) {
        $column = New-Object Windows.Controls.ColumnDefinition
        if ($width -eq '*') { $column.Width = New-Object Windows.GridLength(1, [Windows.GridUnitType]::Star) }
        elseif ($width -eq 'Auto') { $column.Width = [Windows.GridLength]::Auto }
        else { $column.Width = New-Object Windows.GridLength([double]$width) }
        [void]$grid.ColumnDefinitions.Add($column)
    }
    return $grid
}

function Add-ToGrid($Grid, $Element, [int]$Column) {
    [Windows.Controls.Grid]::SetColumn($Element, $Column)
    [void]$Grid.Children.Add($Element)
}

# ---- Pages ----------------------------------------------------------------------------------------------------------

function New-FolderRow([string]$Label, [string]$Key, [string]$Hint) {
    $panel = New-Object Windows.Controls.StackPanel
    $panel.Margin = New-Object Windows.Thickness(0, 8, 0, 0)
    $grid = New-Grid @('130', '*', 'Auto')
    $name = New-Text $Label 'Body'
    $name.FontWeight = [Windows.FontWeights]::SemiBold
    $name.VerticalAlignment = [Windows.VerticalAlignment]::Center
    Add-ToGrid $grid $name 0
    $box = New-Object Windows.Controls.TextBox
    $box.Tag = $Key
    Set-Tip $box $Hint
    Add-ToGrid $grid $box 1
    $button = New-Object Windows.Controls.Button
    $button.Content = 'Browse...'
    $button.Tag = $Key
    Add-ToGrid $grid $button 2
    [void]$panel.Children.Add($grid)
    $found = New-Text '' 'Muted'
    $found.Margin = New-Object Windows.Thickness(130, 3, 0, 0)
    [void]$panel.Children.Add($found)
    $box.Add_LostFocus({ param($source, $e) Invoke-Handler { Set-Folder $source.Tag $source.Text } })
    $box.Add_KeyDown({ param($source, $e) if ($e.Key -eq [Windows.Input.Key]::Return) { Invoke-Handler { Set-Folder $source.Tag $source.Text } } })
    $button.Add_Click({ param($source, $e) Invoke-Handler { Select-Folder $source.Tag } })
    return @{ Panel = $panel; Box = $box; Found = $found }
}

function Set-Folder([string]$Key, [string]$Path) {
    $Path = ([string]$Path).Trim().Trim('"').TrimEnd('\')
    if ($Path -match '^[A-Za-z]:$') { $Path += '\' }
    if ([string]$script:State[$Key] -eq $Path) { return }
    $script:State[$Key] = $Path
    Update-View
    Save-StateIfAllowed
}

function Select-Folder([string]$Key) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.ShowNewFolderButton = $false
    if ($Key -eq 'EmulatorDir') { $dialog.Description = "Select the emulator folder (the one that holds $($script:Cfg.emulator.executable))" }
    else { $dialog.Description = 'Select the extracted game folder (the dump: it holds eboot.bin and sce_sys)' }
    $current = [string]$script:State[$Key]
    if ($current -and (Test-Path -LiteralPath $current -PathType Container)) { $dialog.SelectedPath = $current }
    if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK -and $dialog.SelectedPath) { Set-Folder $Key $dialog.SelectedPath }
}

function Build-PlayPage {
    $page = $ui.PlayHost
    [void]$page.Children.Add((New-Text 'Play' 'H1'))
    $note = New-Text "$($script:Cfg.title.name) ($($script:Cfg.title.id), version $($script:Cfg.title.version)) on KytyPS5. Settings for $(Get-ProfileBuildText)." 'Muted'
    $note.Margin = New-Object Windows.Thickness(0, 2, 0, 12)
    [void]$page.Children.Add($note)

    $card = New-Card 'Folders'
    $ui.EmulatorRow = New-FolderRow 'Emulator folder' 'EmulatorDir' "The folder that holds $($script:Cfg.emulator.executable). Type a path and press Enter, or use Browse."
    $ui.GameRow = New-FolderRow 'Game folder' 'GameDir' 'The extracted game (the dump): the folder that holds eboot.bin and sce_sys\param.json.'
    [void]$card.Panel.Children.Add($ui.EmulatorRow.Panel)
    [void]$card.Panel.Children.Add($ui.GameRow.Panel)
    $ui.DriveText = New-Text '' 'Muted'
    $ui.DriveText.Margin = New-Object Windows.Thickness(130, 8, 0, 0)
    [void]$card.Panel.Children.Add($ui.DriveText)
    [void]$page.Children.Add($card.Border)

    $card = New-Card 'Preset' 'A preset sets the switches of the Settings page. Change single switches there afterwards if you like.'
    $grid = New-Object Windows.Controls.Primitives.UniformGrid
    $grid.Rows = 1
    $grid.Margin = New-Object Windows.Thickness(0, 10, -10, 0)
    foreach ($preset in $script:Cfg.presets) {
        $button = New-Object Windows.Controls.RadioButton
        $button.Style = $script:Window.FindResource('PresetCard')
        $button.Tag = [string]$preset.id
        $content = New-Object Windows.Controls.StackPanel
        $title = New-Text ([string]$preset.label) 'Body'
        $title.FontWeight = [Windows.FontWeights]::SemiBold
        $title.FontSize = 14.5
        [void]$content.Children.Add($title)
        $description = New-Text ([string]$preset.description) 'Muted'
        $description.Margin = New-Object Windows.Thickness(0, 4, 0, 0)
        [void]$content.Children.Add($description)
        $button.Content = $content
        if ($preset.PSObject.Properties['note']) { Set-Tip $button ([string]$preset.note) }
        $button.Add_Click({ param($source, $e) Invoke-Handler { Select-Preset $source.Tag } })
        [void]$grid.Children.Add($button)
        $script:PresetButtons[[string]$preset.id] = $button
    }
    [void]$card.Panel.Children.Add($grid)
    $ui.PresetNote = New-Text '' 'Muted'
    $ui.PresetNote.Margin = New-Object Windows.Thickness(0, 8, 0, 0)
    [void]$card.Panel.Children.Add($ui.PresetNote)
    [void]$page.Children.Add($card.Border)

    $card = New-Card 'This start'
    $ui.SummaryPanel = New-Object Windows.Controls.StackPanel
    [void]$card.Panel.Children.Add($ui.SummaryPanel)
    [void]$page.Children.Add($card.Border)

    $card = New-Card 'Last run'
    $ui.LastRunText = New-Text 'The launcher has not started the game yet in this session.' 'Mono'
    [void]$card.Panel.Children.Add($ui.LastRunText)
    [void]$page.Children.Add($card.Border)
}

function Select-Preset([string]$Id) {
    $preset = @($script:Cfg.presets | Where-Object { $_.id -eq $Id })[0]
    Set-PresetValues $script:State.Vals $preset
    Update-View
    Save-StateIfAllowed
    Set-Status "Preset: $($preset.label)"
}

function Add-SwitchRow($Panel, $Switch) {
    $id = [string]$Switch.id
    $row = New-Object Windows.Controls.StackPanel
    $row.Margin = New-Object Windows.Thickness(0, 12, 0, 0)
    $head = New-Object Windows.Controls.DockPanel
    $label = New-Text ([string]$Switch.label) 'Body'
    $label.Width = 262
    $label.FontWeight = [Windows.FontWeights]::SemiBold
    $label.VerticalAlignment = [Windows.VerticalAlignment]::Center
    [Windows.Controls.DockPanel]::SetDock($label, [Windows.Controls.Dock]::Left)
    [void]$head.Children.Add($label)
    $pill = New-Pill
    [Windows.Controls.DockPanel]::SetDock($pill.Border, [Windows.Controls.Dock]::Right)
    [void]$head.Children.Add($pill.Border)
    $options = New-Object Windows.Controls.WrapPanel
    $buttons = @{}
    foreach ($value in @(Get-SwitchValues $Switch)) {
        $part = Get-SwitchPart $Switch $value
        $button = New-Object Windows.Controls.RadioButton
        $button.Style = $script:Window.FindResource('Seg')
        $button.GroupName = "switch_$id"
        $button.Content = $part.Label
        $button.Tag = "$id|$value"
        $tip = $part.Explain
        $marker = Get-MarkerText $part.Marker
        if ($marker) { $tip = "[$marker] $tip" }
        if ($part.Test) { $tip += "`n`n" + $part.Test }
        Set-Tip $button $tip
        $button.Add_Checked({ param($source, $e) Invoke-Handler { Set-SwitchValue $source.Tag } })
        [void]$options.Children.Add($button)
        $buttons[$value] = $button
    }
    [void]$head.Children.Add($options)
    [void]$row.Children.Add($head)
    $explain = New-Text '' 'Muted'
    $explain.Margin = New-Object Windows.Thickness(262, 1, 0, 0)
    [void]$row.Children.Add($explain)
    if ($Switch.type -eq 'envset') {
        $list = New-Object Windows.Controls.StackPanel
        $list.Margin = New-Object Windows.Thickness(0, 8, 0, 0)
        foreach ($item in $Switch.items) {
            $grid = New-Grid @('392', '*')
            $grid.Margin = New-Object Windows.Thickness(0, 2, 0, 2)
            $name = New-Text "$($item.name)=$($item.value)" 'Mono'
            Add-ToGrid $grid $name 0
            $what = New-Text ([string]$item.explain) 'Muted'
            $what.FontSize = 12.5
            Add-ToGrid $grid $what 1
            if ($item.PSObject.Properties['note']) { Set-Tip $grid ([string]$item.note) }
            [void]$list.Children.Add($grid)
        }
        [void]$row.Children.Add($list)
    }
    [void]$Panel.Children.Add($row)
    $script:Rows[$id] = @{ Switch = $Switch; Buttons = $buttons; Pill = $pill; Explain = $explain }
}

function Set-SwitchValue([string]$Tag) {
    if ($script:Syncing) { return }
    $id, $value = $Tag -split '\|', 2
    if ([string]$script:State.Vals[$id] -eq $value) { return }
    $script:State.Vals[$id] = $value
    Update-View
    Save-StateIfAllowed
}

function Build-SwitchPages {
    foreach ($pageName in @('settings', 'advanced')) {
        $page = $ui.SettingsHost
        $title = 'Settings'
        $note = 'Each switch says whether it changes the picture. "exact" means the picture stays the same. Hover over a choice for details.'
        if ($pageName -eq 'advanced') {
            $page = $ui.AdvancedHost
            $title = 'Advanced'
            $note = "Switches of the emulator itself, as of $(Get-ProfileBuildText). Another emulator build ignores the ones it does not know."
        }
        [void]$page.Children.Add((New-Text $title 'H1'))
        $text = New-Text $note 'Muted'
        $text.Margin = New-Object Windows.Thickness(0, 2, 0, 12)
        [void]$page.Children.Add($text)
        foreach ($group in @($script:Cfg.groups | Where-Object { $_.page -eq $pageName })) {
            $card = New-Card ([string]$group.title)
            foreach ($switch in @($script:Cfg.switches | Where-Object { $_.group -eq $group.id })) { Add-SwitchRow $card.Panel $switch }
            [void]$page.Children.Add($card.Border)
        }
    }
    $page = $ui.AdvancedHost
    $card = New-Card 'Extra environment' 'NAME=VALUE;NAME2=VALUE2 - set for the emulator after everything else, so it can replace a switch above.'
    $ui.ExtraBox = New-Object Windows.Controls.TextBox
    $ui.ExtraBox.FontFamily = New-Object Windows.Media.FontFamily('Consolas')
    $ui.ExtraBox.Margin = New-Object Windows.Thickness(0, 8, 0, 0)
    $ui.ExtraBox.Add_LostFocus({ param($source, $e) Invoke-Handler { Set-ExtraEnvironment $source.Text } })
    $ui.ExtraBox.Add_KeyDown({ param($source, $e) if ($e.Key -eq [Windows.Input.Key]::Return) { Invoke-Handler { Set-ExtraEnvironment $source.Text } } })
    [void]$card.Panel.Children.Add($ui.ExtraBox)
    $ui.ExtraNote = New-Text '' 'Muted'
    $ui.ExtraNote.Margin = New-Object Windows.Thickness(0, 4, 0, 0)
    [void]$card.Panel.Children.Add($ui.ExtraNote)
    [void]$page.Children.Add($card.Border)

    $card = New-Card 'Title patch file' 'Written at Launch from the title mods chosen above, and passed to the emulator with --game-patch.'
    $ui.PatchText = New-Text '' 'Mono'
    $ui.PatchText.Margin = New-Object Windows.Thickness(0, 8, 0, 0)
    [void]$card.Panel.Children.Add($ui.PatchText)
    [void]$page.Children.Add($card.Border)
}

function Set-ExtraEnvironment([string]$Text) {
    $Text = ([string]$Text).Trim()
    if ([string]$script:State.ExtraEnv -eq $Text) { return }
    $script:State.ExtraEnv = $Text
    Update-View
    Save-StateIfAllowed
}

function Build-ShadersPage {
    $page = $ui.ShadersHost
    [void]$page.Children.Add((New-Text 'Shaders' 'H1'))
    $text = New-Text 'The emulator keeps compiled shaders and pipelines per title in its _PipelineCache folder (the shader store). With a matching store a start compiles everything before the title runs; without one it compiles while you play.' 'Muted'
    $text.Margin = New-Object Windows.Thickness(0, 2, 0, 12)
    [void]$page.Children.Add($text)

    $card = New-Card 'Shader store of this emulator folder'
    $ui.StoreText = New-Text '' 'Mono'
    $ui.StoreText.Margin = New-Object Windows.Thickness(0, 6, 0, 0)
    [void]$card.Panel.Children.Add($ui.StoreText)
    $ui.StoreAdvice = New-Text '' 'Body'
    $ui.StoreAdvice.Margin = New-Object Windows.Thickness(0, 8, 0, 0)
    [void]$card.Panel.Children.Add($ui.StoreAdvice)
    $buttons = New-Object Windows.Controls.StackPanel
    $buttons.Orientation = [Windows.Controls.Orientation]::Horizontal
    $buttons.Margin = New-Object Windows.Thickness(-8, 12, 0, 0)
    foreach ($entry in @(@('StoreRefreshBtn', 'Refresh'), @('PrepareBtn', 'Prepare shaders (guided run)...'), @('CopyBtn', 'Copy emulator folder keeping times...'))) {
        $button = New-Object Windows.Controls.Button
        $button.Content = $entry[1]
        $ui[$entry[0]] = $button
        [void]$buttons.Children.Add($button)
    }
    [void]$card.Panel.Children.Add($buttons)
    [void]$page.Children.Add($card.Border)

    $card = New-Card 'Prepare shaders: what it is today'
    $lines = @(
        'The emulator has no offline shader compiler: a PS5 title hands its shaders to the system while it runs, so a store can only be filled by playing. "Prepare shaders" therefore starts the game with your current settings and asks you to walk through the list below once. Expect hitches during that run; the next start reuses what was stored.'
        'The relaxed float mode has its own store (PPSA23566.f2.*): prepare it with that mode chosen.'
    )
    foreach ($line in $lines) {
        $text = New-Text $line 'Muted'
        $text.Margin = New-Object Windows.Thickness(0, 4, 0, 0)
        [void]$card.Panel.Children.Add($text)
    }
    $number = 1
    foreach ($step in $script:Cfg.shaderStore.prepareSteps) {
        $text = New-Text "$number. $step" 'Body'
        $text.Margin = New-Object Windows.Thickness(10, 4, 0, 0)
        [void]$card.Panel.Children.Add($text)
        $number++
    }
    [void]$page.Children.Add($card.Border)

    $card = New-Card 'NVIDIA driver shader cache (report only)'
    $ui.NvidiaText = New-Text 'Open this page to read it.' 'Mono'
    $ui.NvidiaText.Margin = New-Object Windows.Thickness(0, 6, 0, 0)
    [void]$card.Panel.Children.Add($ui.NvidiaText)
    [void]$page.Children.Add($card.Border)
}

function Update-ShadersPage([switch]$Full) {
    $plan = $script:Plan
    $lines = New-Object System.Collections.Generic.List[string]
    foreach ($mode in @(0, 2)) {
        $store = $plan.Store
        if ($mode -ne $plan.FloatMode) { $store = Get-StoreInfo $plan.Emulator $mode }
        $chosen = ''
        if ($mode -eq $plan.FloatMode) { $chosen = '   <- used by the current settings' }
        $lines.Add("$($store.Summary)$chosen")
        foreach ($line in @($store.Lines)) { $lines.Add("    $line") }
        $lines.Add('')
    }
    $lines.Add("Cache drive: $($plan.Drive.Text)")
    $ui.StoreText.Text = ($lines -join "`n")
    $advice = ''
    $color = '#6EE7B7'
    if (-not $plan.Emulator.Found) {
        $advice = 'Choose the emulator folder on the Play page first.'
        $color = '#93A0B6'
    } elseif ($plan.Store.State -eq 'stale') {
        $advice = 'The store of the chosen float mode was written by an executable with another write time, so the emulator will not use it. If this folder is a copy of a prepared one, the copy did not keep the write time of the executable (some copy and archive tools do that): copy it again with "Copy emulator folder keeping times". If the executable is a new build, prepare the shaders once.'
        $color = '#FCD34D'
    } elseif ($plan.Store.State -eq 'missing') {
        $advice = 'There is no store for the chosen float mode yet. The first run compiles while you play: use "Prepare shaders" once.'
        $color = '#FCD34D'
    } else {
        $advice = 'The store of the chosen float mode matches this executable.'
    }
    if ($script:ShaderNote) { $advice += "`n" + $script:ShaderNote }
    $ui.StoreAdvice.Text = $advice
    $ui.StoreAdvice.Foreground = Get-Brush $color
    if ($Full) {
        $nvidia = @((Get-NvidiaCacheInfo).Lines)
        $cards = @(Get-GpuText | ForEach-Object { "Card: $_" })
        $ui.NvidiaText.Text = (($cards + $nvidia) -join "`n")
    }
}

function Show-Page([string]$Name) {
    $script:CurrentPage = $Name
    foreach ($page in @('Play', 'Settings', 'Advanced', 'Shaders', 'DryRun', 'Report')) {
        $visibility = [Windows.Visibility]::Collapsed
        if ($page -eq $Name) { $visibility = [Windows.Visibility]::Visible }
        $ui["Page$page"].Visibility = $visibility
        $ui["Nav$page"].IsChecked = ($page -eq $Name)
    }
    if ($Name -eq 'Shaders') { Update-ShadersPage -Full }
    if ($Name -eq 'DryRun') { Show-DryRun }
}

function Show-DryRun {
    $script:Plan = New-Plan $script:State
    $ui.DryText.Text = Format-Plan $script:Plan
    $ui.DryText.ScrollToHome()
}

function Add-SummaryLine([string]$Text, [string]$Color = '', [string]$Style = 'Body') {
    $block = New-Text $Text $Style
    $block.Margin = New-Object Windows.Thickness(0, 3, 0, 0)
    if ($Color) { $block.Foreground = Get-Brush $Color }
    [void]$ui.SummaryPanel.Children.Add($block)
}

# Recomputes the plan from the state and shows it everywhere.
function Update-View {
    $script:Plan = New-Plan $script:State
    $plan = $script:Plan
    $script:Syncing = $true
    try {
        foreach ($id in $script:Rows.Keys) {
            $row = $script:Rows[$id]
            $value = [string]$plan.Vals[$id]
            foreach ($key in $row.Buttons.Keys) { $row.Buttons[$key].IsChecked = ($key -eq $value) }
            $part = Get-SwitchPart $row.Switch $value
            Set-Pill $row.Pill $part.Marker
            $row.Explain.Text = $part.Explain
        }
        foreach ($id in $script:PresetButtons.Keys) { $script:PresetButtons[$id].IsChecked = ($id -eq $plan.PresetId) }
        if ($ui.EmulatorRow.Box.Text -ne [string]$script:State.EmulatorDir) { $ui.EmulatorRow.Box.Text = [string]$script:State.EmulatorDir }
        if ($ui.GameRow.Box.Text -ne [string]$script:State.GameDir) { $ui.GameRow.Box.Text = [string]$script:State.GameDir }
        if ($ui.ExtraBox.Text -ne [string]$script:State.ExtraEnv) { $ui.ExtraBox.Text = [string]$script:State.ExtraEnv }
    } finally { $script:Syncing = $false }

    $good = '#6EE7B7'; $warn = '#FCD34D'; $bad = '#FF9A9A'; $muted = '#93A0B6'
    $ui.EmulatorRow.Found.Text = $plan.Emulator.Text
    $color = $muted
    if ($plan.Emulator.Found -and $plan.Emulator.MatchesProfile) { $color = $good } elseif ($plan.Emulator.Found -and $plan.Emulator.KnownListed) { $color = $warn } elseif ($plan.Emulator.Found) { $color = $good } elseif ($plan.Emulator.Dir) { $color = $bad }
    $ui.EmulatorRow.Found.Foreground = Get-Brush $color
    $ui.GameRow.Found.Text = $plan.Game.Text
    $color = $muted
    if ($plan.Game.Found -and $plan.Game.TitleMatches -and $plan.Game.VersionMatches) { $color = $good } elseif ($plan.Game.Found -and $plan.Game.TitleMatches) { $color = $warn } elseif ($plan.Game.Dir) { $color = $bad }
    $ui.GameRow.Found.Foreground = Get-Brush $color
    $ui.DriveText.Text = ''
    if ($plan.Drive.Text) { $ui.DriveText.Text = "Drive that holds the caches: $($plan.Drive.Text)" }

    if ($plan.PresetId) {
        $ui.PresetNote.Visibility = [Windows.Visibility]::Collapsed
    } else {
        $ui.PresetNote.Text = 'Custom: the switches differ from every preset.'
        $ui.PresetNote.Visibility = [Windows.Visibility]::Visible
    }

    $ui.SummaryPanel.Children.Clear()
    foreach ($group in @(@('picture', 'Changes the picture'), @('flow', 'Changes game flow'), @('unproven', 'Not proven exact'))) {
        $names = @($plan.Settings | Where-Object { $_.Marker -eq $group[0] } | ForEach-Object { "$($_.Label): $($_.ValueLabel)" })
        if ($names.Count) {
            $color = ''
            if ($group[0] -eq 'unproven') { $color = $bad }
            Add-SummaryLine "$($group[1]): $($names -join '; ')" $color
        }
    }
    if (-not @($plan.Settings | Where-Object { $_.Marker -eq 'picture' -or $_.Marker -eq 'unproven' }).Count) { Add-SummaryLine 'Nothing here changes the picture.' $good }
    if ($plan.PatchPath) {
        Add-SummaryLine "Title mods that will be enabled ($(@($plan.Patch.Mods).Count)):"
        foreach ($mod in @($plan.Patch.Mods)) { Add-SummaryLine "      $($mod.Plain)" }
        Add-SummaryLine "They are written to $($plan.PatchPath) at Launch. A file there that the launcher did not write itself is kept once, beside it, as <name>.backup-<date>-<time>." $muted
    } else {
        Add-SummaryLine 'No title mod is chosen: no patch file is written or passed.' $muted
    }
    $color = $warn
    if ($plan.Store.State -eq 'warm') { $color = $good }
    Add-SummaryLine "Shader store, $($plan.Store.Summary)" $color
    foreach ($problem in @($plan.Problems)) { Add-SummaryLine "Problem: $problem" $bad }
    foreach ($warning in @($plan.Warnings)) { Add-SummaryLine "Note: $warning" $warn }

    $extra = ConvertFrom-ExtraEnvironment ([string]$script:State.ExtraEnv)
    if (@($extra.Problems).Count) { $ui.ExtraNote.Text = (@($extra.Problems) -join ' '); $ui.ExtraNote.Foreground = Get-Brush $bad }
    elseif ($extra.Pairs.Count) { $ui.ExtraNote.Text = "$($extra.Pairs.Count) variable(s) will be set."; $ui.ExtraNote.Foreground = Get-Brush $muted }
    else { $ui.ExtraNote.Text = 'Empty.'; $ui.ExtraNote.Foreground = Get-Brush $muted }
    if ($plan.PatchPath) {
        $lines = @("File: $($plan.PatchPath)")
        if ($plan.Patch.Sha256) { $lines += "$(@($plan.Patch.Mods).Count) mods, $($plan.Patch.Bytes.Length) bytes, SHA-256 $($plan.Patch.Sha256.Substring(0, 16))" }
        foreach ($mod in @($plan.Patch.Mods)) { $lines += "  on  $($mod.Plain)" }
        $lines += 'A file there that the launcher did not write itself is kept once as <name>.backup-<date>-<time>.'
        $ui.PatchText.Text = ($lines -join "`n")
    } else {
        $ui.PatchText.Text = 'No title mod is chosen: no file is written and --game-patch is not passed.'
    }
    $ui.LaunchBtn.IsEnabled = ($null -eq $script:Run)
    if ($script:CurrentPage -eq 'Shaders') { Update-ShadersPage }
    if ($script:CurrentPage -eq 'DryRun') { $ui.DryText.Text = Format-Plan $plan }
}

# ---- Actions --------------------------------------------------------------------------------------------------------

function Start-Game([string]$Purpose) {
    if ($script:Run) { Set-Status 'The game is running.' 'warn'; return }
    $plan = New-Plan $script:State
    $script:Plan = $plan
    if (@($plan.Problems).Count) {
        Show-Page 'Play'
        Update-View
        Set-Status ('Not started: ' + (@($plan.Problems) -join ' ')) 'bad'
        return
    }
    if ($plan.Running) { Set-Status 'The emulator is already running. Close it first.' 'bad'; return }
    $run = Start-Emulator $plan $Purpose
    $script:Run = $run
    Save-StateIfAllowed
    $ui.LaunchBtn.IsEnabled = $false
    $where = ''
    if ($run.ConsoleLog) { $where = " Console log: $($run.ConsoleLog)" }
    Set-Status "Started. $($run.PatchNote).$where" 'ok'
    if (-not $SelfTest) { $script:Window.WindowState = [Windows.WindowState]::Minimized }
}

# Called every two seconds: notices the end of the game and says what the run did.
function Watch-Game {
    if (-not $script:Run) { return }
    $run = $script:Run
    $code = [Ufc6LauncherNative]::ExitCode($run.Handle)
    if ($code -eq -1) { return }
    [Ufc6LauncherNative]::Close($run.Handle)
    $script:Run = $null
    $exit = 'unknown'
    if ($code -ge 0) { $exit = [string][BitConverter]::ToInt32([BitConverter]::GetBytes([uint32]$code), 0) }
    $minutes = [Math]::Round(((Get-Date) - $run.Started).TotalMinutes, 1)
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("Ended $(Format-Time (Get-Date)) after $($minutes.ToString([Globalization.CultureInfo]::InvariantCulture)) min, exit code $exit.")
    Update-View
    $after = $script:Plan.Store
    if ($after.FloatMode -ne $run.StoreBefore.FloatMode) { $after = Get-StoreInfo $script:Plan.Emulator $run.StoreBefore.FloatMode }
    $change = Get-StoreChangeText $run.StoreBefore $after
    if ($change) { $lines.Add($change) }
    $summary = Get-RunSummary $run.ConsoleLog
    foreach ($line in @($summary.Lines)) { $lines.Add($line) }
    if ($run.ConsoleLog) { $lines.Add("Console log: $($run.ConsoleLog)") }
    $ui.LastRunText.Text = ($lines -join "`n")
    $ui.LaunchBtn.IsEnabled = $true
    if (-not $SelfTest -and $script:Window.WindowState -eq [Windows.WindowState]::Minimized) { $script:Window.WindowState = [Windows.WindowState]::Normal }
    $kind = 'ok'
    if ($summary.Fatal -or $exit -ne '0') { $kind = 'warn' }
    Set-Status "The game has ended (exit code $exit). See 'Last run' on the Play page." $kind
}

function Start-PrepareShaders {
    $plan = New-Plan $script:State
    $mode = 'the exact float mode'
    if ($plan.FloatMode -gt 0) { $mode = "float mode $($plan.FloatMode)" }
    $steps = @()
    $number = 1
    foreach ($step in $script:Cfg.shaderStore.prepareSteps) { $steps += "$number. $step"; $number++ }
    $text = "Prepare shaders starts the game with the current settings and fills the shader store of $mode ($($plan.Store.ShadersName)).`n`nThere is no offline compile step in the emulator: play through this list once. Expect hitches in this run.`n`n$($steps -join "`n")`n`nStart now?"
    $answer = [System.Windows.MessageBox]::Show($script:Window, $text, 'Prepare shaders', [System.Windows.MessageBoxButton]::OKCancel, [System.Windows.MessageBoxImage]::Information)
    if ($answer -ne [System.Windows.MessageBoxResult]::OK) { return }
    Start-Game 'Prepare shaders (guided first run)'
}

function Start-CopyEmulator {
    $source = [string]$script:State.EmulatorDir
    if (-not $script:Plan.Emulator.Found) { Set-Status 'Choose the emulator folder on the Play page first: it is the source of the copy.' 'warn'; return }
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = "Pick or make an EMPTY folder for the copy of $source"
    $dialog.ShowNewFolderButton = $true
    if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK -or -not $dialog.SelectedPath) { return }
    $destination = $dialog.SelectedPath
    $answer = [System.Windows.MessageBox]::Show($script:Window, "Copy`n  $source`nto`n  $destination`n`nFile times are kept, so the shader stores stay valid in the copy. Nothing in the source is changed.", 'Copy emulator folder keeping times', [System.Windows.MessageBoxButton]::OKCancel, [System.Windows.MessageBoxImage]::Question)
    if ($answer -ne [System.Windows.MessageBoxResult]::OK) { return }
    $script:Window.Cursor = [Windows.Input.Cursors]::Wait
    try { $result = Copy-EmulatorFolder $source $destination } finally { $script:Window.Cursor = $null }
    $script:ShaderNote = $result
    $answer = [System.Windows.MessageBox]::Show($script:Window, "$result`n`nUse the copy as the emulator folder now?", 'Copy finished', [System.Windows.MessageBoxButton]::YesNo, [System.Windows.MessageBoxImage]::Question)
    if ($answer -eq [System.Windows.MessageBoxResult]::Yes) { Set-Folder 'EmulatorDir' $destination } else { Update-View }
    Set-Status 'Copy finished.' 'ok'
}

function Open-Folder([string]$Name) {
    $folder = Join-Path $script:DataDir $Name
    if (-not (Test-Path -LiteralPath $folder)) { [void](New-Item -ItemType Directory -Path $folder -Force) }
    Start-Process -FilePath 'explorer.exe' -ArgumentList ('"{0}"' -f $folder) | Out-Null
    Set-Status "Opened $folder"
}

function Save-DryRun {
    $folder = Join-Path $script:DataDir 'reports'
    if (-not (Test-Path -LiteralPath $folder)) { [void](New-Item -ItemType Directory -Path $folder -Force) }
    $file = Join-Path $folder ('ufc6-dryrun-{0}.txt' -f (Get-Date).ToString('yyyyMMdd-HHmmss'))
    [IO.File]::WriteAllText($file, $ui.DryText.Text + "`r`n", (New-Object Text.UTF8Encoding($false)))
    Set-Status "Dry run written: $file" 'ok'
}

function New-Report {
    $script:Window.Cursor = [Windows.Input.Cursors]::Wait
    try { $saved = Save-Report $script:State } finally { $script:Window.Cursor = $null }
    $ui.ReportText.Text = $saved.Text
    $ui.ReportText.ScrollToHome()
    Set-Status "Report written: $($saved.File)" 'ok'
}

function Initialize-Window {
    Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase
    try { Add-Type -AssemblyName System.Xaml } catch { }
    # The test modes draw on the CPU, so they never touch the graphics card.
    if ($script:ReadOnly) { [Windows.Media.RenderOptions]::ProcessRenderMode = [Windows.Interop.RenderMode]::SoftwareOnly }
    $script:Window = [Windows.Markup.XamlReader]::Parse($Xaml)
    foreach ($match in [regex]::Matches($Xaml, 'x:Name="([A-Za-z0-9_]+)"')) {
        $name = $match.Groups[1].Value
        if ($name -eq 'PART_Track') { continue }
        $ui[$name] = $script:Window.FindName($name)
    }
    $ui.BuildNote.Text = "Settings for $(Get-ProfileBuildText).`nSettings, logs and reports are kept in`n$($script:DataDir)"
    Build-PlayPage
    Build-SwitchPages
    Build-ShadersPage

    foreach ($page in @('Play', 'Settings', 'Advanced', 'Shaders', 'DryRun', 'Report')) {
        $ui["Nav$page"].Add_Click({ param($source, $e) Invoke-Handler { Show-Page ([string]$source.Tag) } })
    }
    $ui.LaunchBtn.Add_Click({ Invoke-Handler { Start-Game 'Launch' } })
    $ui.DryBtn.Add_Click({ Invoke-Handler { Show-Page 'DryRun'; Set-Status 'Dry run: nothing was started or written.' } })
    $ui.DryAgainBtn.Add_Click({ Invoke-Handler { Show-DryRun; Set-Status 'Dry run refreshed.' } })
    $ui.DryCopyBtn.Add_Click({ Invoke-Handler { [Windows.Clipboard]::SetText($ui.DryText.Text); Set-Status 'Copied.' } })
    $ui.DrySaveBtn.Add_Click({ Invoke-Handler { Save-DryRun } })
    $ui.LogsBtn.Add_Click({ Invoke-Handler { Open-Folder 'logs' } })
    $ui.ReportMakeBtn.Add_Click({ Invoke-Handler { New-Report } })
    $ui.ReportFolderBtn.Add_Click({ Invoke-Handler { Open-Folder 'reports' } })
    $ui.ReportCopyBtn.Add_Click({ Invoke-Handler { if ($ui.ReportText.Text) { [Windows.Clipboard]::SetText($ui.ReportText.Text); Set-Status 'Copied.' } } })
    $ui.StoreRefreshBtn.Add_Click({ Invoke-Handler { Update-View; Update-ShadersPage -Full; Set-Status 'Shader cache state read again.' } })
    $ui.PrepareBtn.Add_Click({ Invoke-Handler { Start-PrepareShaders } })
    $ui.CopyBtn.Add_Click({ Invoke-Handler { Start-CopyEmulator } })
    $script:Window.Add_Closing({ if ($script:Run) { try { [Ufc6LauncherNative]::Close($script:Run.Handle) } catch { } } })
}

function Invoke-UiPump {
    $frame = New-Object Windows.Threading.DispatcherFrame
    $callback = [Windows.Threading.DispatcherOperationCallback] { param($f) $f.Continue = $false; $null }
    [void][Windows.Threading.Dispatcher]::CurrentDispatcher.BeginInvoke([Windows.Threading.DispatcherPriority]::ContextIdle, $callback, $frame)
    [Windows.Threading.Dispatcher]::PushFrame($frame)
}

# Renders the window's content into a PNG without showing a window.
function Save-Snapshot([string]$Page, [string]$File, [int]$Height) {
    Show-Page $Page
    $visual = $ui.Root
    $width = 1180
    foreach ($pass in 1..2) {
        $visual.Measure((New-Object Windows.Size($width, $Height)))
        $visual.Arrange((New-Object Windows.Rect(0, 0, $width, $Height)))
        $visual.UpdateLayout()
        Invoke-UiPump
    }
    $bitmap = New-Object Windows.Media.Imaging.RenderTargetBitmap($width, $Height, 96, 96, [Windows.Media.PixelFormats]::Pbgra32)
    $bitmap.Render($visual)
    $encoder = New-Object Windows.Media.Imaging.PngBitmapEncoder
    $encoder.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bitmap))
    $stream = [IO.File]::Create($File)
    try { $encoder.Save($stream) } finally { $stream.Dispose() }
    Write-Host ('snapshot: {0} ({1}x{2})' -f $File, $width, $Height)
}

try {
    if ($script:ReadOnly) { try { [Diagnostics.Process]::GetCurrentProcess().PriorityClass = [Diagnostics.ProcessPriorityClass]::BelowNormal } catch { } }
    Initialize-Ufc6Core -Root $root -ProfileFile $ProfileFile -SettingsFile $SettingsFile -Probe:(-not $script:ReadOnly)
    $script:State = Get-StartState
    Initialize-Window
    Update-View
    if ($script:State.FirstRun) { Save-StateIfAllowed }
    if ($script:State.FirstRun -and -not ($script:Plan.Emulator.Found -and $script:Plan.Game.Found)) {
        if ($script:Plan.Emulator.Found) { Set-Status 'First start: choose the game folder (the folder that holds eboot.bin), then press Launch.' }
        else { Set-Status 'First start: choose the emulator folder and the game folder, then press Launch.' }
    } elseif (@($script:Plan.Problems).Count) {
        Set-Status (@($script:Plan.Problems)[0]) 'warn'
    } else {
        Set-Status 'Ready.'
    }

    if ($Snapshot) {
        if (-not (Test-Path -LiteralPath $Snapshot)) { [void](New-Item -ItemType Directory -Path $Snapshot -Force) }
        foreach ($page in @('Play', 'Settings', 'Advanced', 'Shaders', 'DryRun', 'Report')) {
            if ($page -eq 'Report') { $ui.ReportText.Text = New-ReportText $script:State }
            Save-Snapshot $page (Join-Path $Snapshot "page-$($page.ToLowerInvariant()).png") $SnapshotHeight
        }
        exit 0
    }

    $timer = New-Object Windows.Threading.DispatcherTimer
    $timer.Interval = [TimeSpan]::FromSeconds(2)
    $timer.Add_Tick({ Invoke-Handler { Watch-Game } })
    $timer.Start()

    if ($SelfTest) {
        # The real window, off-screen and without the focus; every page is shown once, then it closes itself.
        $script:Window.WindowStartupLocation = [Windows.WindowStartupLocation]::Manual
        $script:Window.Left = -30000
        $script:Window.Top = -30000
        $script:Window.ShowActivated = $false
        $script:Window.ShowInTaskbar = $false
        $script:TestLog = New-Object System.Collections.Generic.List[string]
        $script:Window.Add_ContentRendered({
            try {
                $script:TestLog.Add("window: visible = $($script:Window.IsVisible), size = $([int]$script:Window.ActualWidth) x $([int]$script:Window.ActualHeight), has the focus = $($script:Window.IsActive)")
                foreach ($page in @('Settings', 'Advanced', 'Shaders', 'DryRun', 'Report', 'Play')) { Show-Page $page; Invoke-UiPump }
                $script:TestLog.Add("pages shown: 6; switch rows: $($script:Rows.Count); preset buttons: $($script:PresetButtons.Count)")
                foreach ($preset in $script:Cfg.presets) {
                    Select-Preset ([string]$preset.id)
                    Invoke-UiPump
                    $checked = @($script:PresetButtons.Keys | Where-Object { $script:PresetButtons[$_].IsChecked })
                    $script:TestLog.Add("preset '$($preset.id)': checked button = $($checked -join ','); plan preset = $($script:Plan.PresetId); mods = $(@($script:Plan.Patch.Mods).Count); problems = $(@($script:Plan.Problems).Count)")
                }
                $first = @($script:Cfg.switches)[0]
                $other = @(Get-SwitchValues $first | Where-Object { $_ -ne $script:State.Vals[[string]$first.id] })[0]
                $script:Rows[[string]$first.id].Buttons[$other].IsChecked = $true
                Invoke-UiPump
                $script:TestLog.Add("clicked '$($first.id)' = $other -> state = $($script:State.Vals[[string]$first.id]); preset now = '$($script:Plan.PresetId)' (custom when empty)")
                Show-Page 'DryRun'
                $script:TestLog.Add("dry run text: $($ui.DryText.Text.Length) characters")
                if ($script:Cfg.emulator.PSObject.Properties['testStub'] -and $script:Cfg.emulator.testStub) {
                    # A test profile names a stand-in for the emulator: press Launch and wait for its end.
                    Start-Game 'Self-test launch of the stand-in executable'
                    $script:TestLog.Add("launch pressed: running = $($null -ne $script:Run); status = $($ui.StatusText.Text)")
                    $deadline = (Get-Date).AddSeconds(20)
                    while ($script:Run -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200; Watch-Game; Invoke-UiPump }
                    $script:TestLog.Add("stand-in ended: $($null -eq $script:Run); last run = $($ui.LastRunText.Text -replace '\s*\n\s*', ' | ')")
                }
            } catch { $script:TestLog.Add('SELFTEST ERROR: ' + $_.Exception.Message) }
            finally { $watchdog.Stop(); $closer.Start() }
        })
        $closer = New-Object Windows.Threading.DispatcherTimer
        $closer.Interval = [TimeSpan]::FromSeconds([Math]::Max(1, $CloseAfter))
        $closer.Add_Tick({ $closer.Stop(); $script:Window.Close() })
        $watchdog = New-Object Windows.Threading.DispatcherTimer
        $watchdog.Interval = [TimeSpan]::FromSeconds(90)
        $watchdog.Add_Tick({ $watchdog.Stop(); $script:TestLog.Add('SELFTEST ERROR: the window was not drawn within 90 s'); $script:Window.Close() })
        $watchdog.Start()
        # Show() and a message loop of its own, not ShowDialog(): a modal window may activate itself.
        $script:TestFrame = New-Object Windows.Threading.DispatcherFrame
        $script:Window.Add_Closed({ $script:TestFrame.Continue = $false })
        $script:Window.Show()
        [Windows.Threading.Dispatcher]::PushFrame($script:TestFrame)
        $timer.Stop()
        foreach ($line in $script:TestLog) { Write-Host $line }
        $failed = @($script:TestLog | Where-Object { $_ -like 'SELFTEST ERROR*' }).Count -or $script:TestLog.Count -lt 7
        Write-Host "settings file written: $(Test-Path -LiteralPath $script:StateFile)"
        if ($failed) { Write-Host 'SELFTEST FAILED'; exit 1 }
        Write-Host 'SELFTEST OK: the window opened, every page was shown, it closed.'
        exit 0
    }

    [void]$script:Window.ShowDialog()
    $timer.Stop()
    exit 0
} catch {
    Show-Fatal ("The UFC 6 launcher could not start.`r`n`r`n" + $_.Exception.Message + "`r`n" + $_.ScriptStackTrace)
    exit 1
}
